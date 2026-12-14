"""Nested G04 evaluation of a ConvNeXt multi-scale pooling classifier.

For each official outer fold, hold one complete positive-bearing acquisition group
out of the outer-training data to select epoch. Then retrain from scratch on all
outer-training groups for that selected epoch count and evaluate the outer fold once.
"""
import csv, json, math, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2

ROOT=Path(__import__("codex_paths").CODEX)
SOURCE=Path(__import__("codex_paths").AICUP)
WORK=SOURCE/"work"
GROUP_CSV=SOURCE/"SolarDefectDataset_supplement"/"train_groups.csv"
RESULTS=ROOT/"results"
MODELS=ROOT/"models"/"pv_multiscale_pool_nested"
LOG=ROOT/"logs"/"pv_multiscale_pool_nested.log"
ARCH="convnext_tiny.fb_in22k_ft_in1k"
SEED=47
FOLDS=(1,)
INNER_GROUP={1:"G02"}
MAX_EPOCHS=9
PATIENCE=3
BATCH=64
LR=1e-4
WD=0.01
RHO=0.05
CONSISTENCY=0.08

for p in (RESULTS,MODELS,LOG.parent): p.mkdir(parents=True,exist_ok=True)
if LOG.exists(): LOG.unlink()
sys.path.insert(0,str(WORK))
import hotspot_cls as H
sys.path.insert(0,str(ROOT/"src"))
import train_pv_palette_dg as palette
from eval_pv_group_crossfit_stack_oof import quota_metrics,rank01

class MultiScalePool(nn.Module):
    """Pretrained ConvNeXt with pooled stage-2/3/4 average and max features."""
    def __init__(self):
        super().__init__()
        import timm
        self.backbone=timm.create_model(ARCH,pretrained=True,features_only=True,out_indices=(1,2,3))
        channels=self.backbone.feature_info.channels()
        dim=2*sum(channels)
        self.norm=nn.LayerNorm(dim)
        self.head=nn.Sequential(nn.Linear(dim,512),nn.GELU(),nn.Dropout(0.25),nn.Linear(512,1))
    def forward(self,x):
        feats=self.backbone(x)
        pooled=[]
        for f in feats:
            pooled.append(torch.cat((F.adaptive_avg_pool2d(f,1).flatten(1),F.adaptive_max_pool2d(f,1).flatten(1)),dim=1))
        return self.head(self.norm(torch.cat(pooled,dim=1)))

def log(obj):
    line=json.dumps(obj,ensure_ascii=False)
    print(line,flush=True)
    with LOG.open("a",encoding="utf-8") as f: f.write(line+chr(10))

def metrics(y,pred):
    y=np.asarray(y,np.uint8); pred=np.asarray(pred,np.float64); p=np.clip(pred,1e-7,1-1e-7)
    return {"n":int(len(y)),"positives":int(y.sum()),"ap":float(palette.average_precision(y,pred)) if y.sum() else None,"bce":float(np.mean(-(y*np.log(p)+(1-y)*np.log(1-p))))}

def load_domains(ids):
    with GROUP_CSV.open("r",encoding="utf-8-sig",newline="") as f: mapping={r["frame_id"]:r["group"] for r in csv.DictReader(f)}
    missing=sorted(set(ids.tolist())-set(mapping))
    if missing: raise RuntimeError(f"missing source group for IDs: {missing[:5]}")
    names=sorted(set(mapping.values())); lookup={n:i for i,n in enumerate(names)}
    return np.asarray([lookup[mapping[i]] for i in ids],np.int16),names,mapping

def balanced_batch(rng,idx,y,domains):
    groups=sorted(np.unique(domains[idx]).tolist()); slots=[BATCH//len(groups)]*len(groups)
    for i in range(BATCH-sum(slots)): slots[i]+=1
    chosen=[]
    for g,n in zip(groups,slots):
        pool=idx[domains[idx]==g]; pos=pool[y[pool]==1]; neg=pool[y[pool]==0]
        if len(pos):
            npos=max(1,round(n*0.25))
            chosen.extend(rng.choice(pos,npos,replace=npos>len(pos)).tolist())
            chosen.extend(rng.choice(neg,n-npos,replace=n-npos>len(neg)).tolist())
        else: chosen.extend(rng.choice(neg,n,replace=n>len(neg)).tolist())
    rng.shuffle(chosen); return np.asarray(chosen,np.int64)

def losses(logits,target,domains):
    per=F.binary_cross_entropy_with_logits(logits,target,reduction="none")
    groups=torch.unique(domains,sorted=True)
    return torch.stack([per[domains==g].mean() for g in groups]),per.mean()

def perturb(model):
    gs=[p.grad.detach().norm(2) for p in model.parameters() if p.grad is not None]
    norm=torch.norm(torch.stack(gs),2).clamp_min(1e-12); eps=[]
    for p in model.parameters():
        if p.grad is None: eps.append(None); continue
        e=p.grad.detach()*(RHO/norm); p.data.add_(e); eps.append(e)
    return eps,float(norm.detach().cpu())

def restore(model,eps):
    with torch.no_grad():
        for p,e in zip(model.parameters(),eps):
            if e is not None: p.sub_(e)

def augment(x):
    x=palette.augment_view(x)
    if random.random()<0.5:
        h,w=x.shape[1:]; dx=random.randint(-w//10,w//10); dy=random.randint(-h//10,h//10)
        mat=np.float32([[1,0,dx],[0,1,dy]])
        x=np.stack([cv2.warpAffine(ch,mat,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101) for ch in x]).astype(np.float32)
    return x

def infer(model,X):
    model.eval(); out=[]
    with torch.no_grad():
        for s in range(0,len(X),384):
            xb=torch.from_numpy(np.asarray(X[s:s+384],np.float32)).to("cuda")
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16): out.append(torch.sigmoid(model(xb).reshape(-1).float()).cpu().numpy())
    return np.concatenate(out)

def fit(arm,fold,stage,train_idx,y,domains,Xg,Xc,epochs,val_idx=None):
    seed=SEED+fold*100+(0 if stage=="inner" else 1000)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed); np.random.seed(seed)
    model=MultiScalePool().to("cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=LR*0.3,weight_decay=WD)
    batches=math.ceil(len(train_idx)/BATCH)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=LR,total_steps=epochs*batches)
    rng=np.random.default_rng(seed+17)
    best_ap=-1.0; best_epoch=0; best_state=None; stale=0; history=[]
    for ep in range(1,epochs+1):
        model.train(); trloss=[]; domvars=[]; gnorms=[]
        for _ in range(batches):
            ix=balanced_batch(rng,train_idx,y,domains)
            xg=np.stack([augment(Xg[i]) for i in ix]); xc=np.stack([augment(Xc[i]) for i in ix])
            xb=torch.from_numpy(np.concatenate([xg,xc])).to("cuda")
            yb=torch.from_numpy(np.tile(y[ix].astype(np.float32),2)).to("cuda")
            db=torch.from_numpy(np.tile(domains[ix].astype(np.int64),2)).to("cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16): z=model(xb).reshape(-1).float()
            dg,ce=losses(z,yb,db); var=torch.var(dg,unbiased=False) if len(dg)>1 else ce.new_zeros(())
            cons=F.smooth_l1_loss(torch.sigmoid(z[:len(ix)]),torch.sigmoid(z[len(ix):]))
            base=ce+CONSISTENCY*cons
            if arm=="erm":
                base.backward(); gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.0).detach().cpu()); opt.step()
            else:
                base.backward(); eps,gn=perturb(model); opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16): z2=model(xb).reshape(-1).float()
                _,ce2=losses(z2,yb,db); cons2=F.smooth_l1_loss(torch.sigmoid(z2[:len(ix)]),torch.sigmoid(z2[len(ix):]))
                (ce2+CONSISTENCY*cons2).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2.0)
                restore(model,eps); opt.step(); ce=ce2
            sched.step(); trloss.append(float(ce.detach().cpu())); domvars.append(float(var.detach().cpu())); gnorms.append(gn)
        row={"epoch":ep,"train_bce":float(np.mean(trloss)),"domain_loss_variance":float(np.mean(domvars)),"grad_norm":float(np.mean(gnorms))}
        if val_idx is not None:
            pv=infer(model,Xc[val_idx]); vm=metrics(y[val_idx],pv); row["inner_validation"]=vm
            if vm["ap"] is not None and vm["ap"]>best_ap:
                best_ap=vm["ap"]; best_epoch=ep; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
            else: stale+=1
        history.append(row); log({"stage":stage,"arm":arm,"fold":fold,**row})
        if val_idx is not None and ep>=4 and stale>=PATIENCE:
            log({"stage":"early_stop","arm":arm,"fold":fold,"epoch":ep,"best_epoch":best_epoch,"best_inner_ap":best_ap}); break
    if val_idx is not None:
        if best_state is None: raise RuntimeError("no inner checkpoint selected")
        model.load_state_dict(best_state)
        torch.save(best_state,MODELS/f"{arm}_fold{fold}_inner_best.pt")
        ret={"best_epoch":best_epoch,"best_inner_ap":float(best_ap),"history":history}
    else:
        ret={"final_epoch":epochs,"history":history}
        torch.save(model.state_dict(),MODELS/f"{arm}_fold{fold}_final_epoch{epochs}.pt")
    return model,opt,sched,ret

def main():
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    torch.set_num_threads(8); torch.backends.cudnn.benchmark=True
    H.set_crop(64,96); H.set_margin(0)
    Xg,y,ids=H.load_dataset(); Xc,yc,idc=palette.load_color_views()
    y=y.astype(np.uint8); ids=ids.astype(str)
    if not np.array_equal(y,yc.astype(np.uint8)) or not np.array_equal(ids,idc.astype(str)): raise RuntimeError("gray/color alignment mismatch")
    fmap=json.loads((WORK/"folds.json").read_text(encoding="utf-8")); fold_ids=np.full(len(y),255,np.uint8)
    for f,ims in fmap.items(): fold_ids[np.isin(ids,ims)]=int(f)
    if np.any(fold_ids==255): raise RuntimeError("unassigned rows")
    domains,names,mapping=load_domains(ids); palette.H.AUG_EXTRA="blur,contrast,zoom,sharp"
    base=np.load(RESULTS/"pv_palette_incumbent_plus_context_oof_ranks.npz",allow_pickle=False)
    ref=np.load(RESULTS/"pv_size_conditional_rank_oof_features.npz",allow_pickle=False)
    base_idx=np.concatenate([np.flatnonzero(np.isin(ids,fmap[str(f)])) for f in (0,1,2)])
    if not np.array_equal(y[base_idx],base["y"].astype(np.uint8)) or not np.array_equal(ids[base_idx],ref["ids"].astype(str)): raise RuntimeError("OOF alignment mismatch")
    posmap={int(r):j for j,r in enumerate(base_idx)}; ycv=base["y"].astype(np.uint8); foldcv=ref["fold_ids"].astype(np.uint8)
    incumbent=base["incumbent_rank"].astype(np.float64); guard=base["claude_rank"].astype(np.float64)
    score={a:np.full(len(base_idx),np.nan,np.float32) for a in ("erm","sam")}; outcomes=[]
    for arm in ("erm","sam"):
        for fold in FOLDS:
            outer_train=np.flatnonzero(fold_ids!=fold); outer_val=np.flatnonzero(fold_ids==fold)
            group_name=INNER_GROUP[fold]; inner_val=outer_train[np.asarray([mapping[ids[i]]==group_name for i in outer_train])]
            inner_train=np.setdiff1d(outer_train,inner_val,assume_unique=True)
            if not len(inner_val) or not y[inner_val].sum() or not y[inner_train].sum(): raise RuntimeError(f"invalid nested split fold={fold} group={group_name}")
            log({"stage":"split","arm":arm,"fold":fold,"inner_group":group_name,"inner_train_n":len(inner_train),"inner_train_pos":int(y[inner_train].sum()),"inner_val_n":len(inner_val),"inner_val_pos":int(y[inner_val].sum()),"outer_n":len(outer_val),"outer_pos":int(y[outer_val].sum())})
            m,opt,sch,sel=fit(arm,fold,"inner",inner_train,y,domains,Xg,Xc,MAX_EPOCHS,inner_val)
            best_epoch=sel["best_epoch"]; del m,opt,sch; torch.cuda.empty_cache()
            fm,fo,fs,final=fit(arm,fold,"final",outer_train,y,domains,Xg,Xc,best_epoch,None)
            pred=infer(fm,Xc[outer_val]); gray_pred=infer(fm,Xg[outer_val]); score[arm][np.asarray([posmap[int(i)] for i in outer_val])]=pred
            out={"arm":arm,"fold":fold,"inner_group":group_name,"selected_epoch":best_epoch,"inner_best_ap":sel["best_inner_ap"],"inner_history":sel["history"],"final_history":final["history"],"outer_color":metrics(y[outer_val],pred),"outer_gray":metrics(y[outer_val],gray_pred)}
            outcomes.append(out); log({"stage":"outer_complete","arm":arm,"fold":fold,"selected_epoch":best_epoch,"inner_best_ap":sel["best_inner_ap"],"outer_color":out["outer_color"]})
            del fm,fo,fs; torch.cuda.empty_cache()
    quota={}
    for arm,raw in score.items():
        if np.isnan(raw).all(): raise RuntimeError(f"missing G04 predictions for {arm}")
        ix=np.asarray([posmap[int(i)] for i in np.flatnonzero(fold_ids==1)])
        blended=incumbent.copy(); blended[ix]=0.95*incumbent[ix]+0.05*rank01(raw[ix])
        quota[arm]={"blend_005":quota_metrics(ycv,guard,blended,foldcv),"candidate_g04_ap":next(o["outer_color"]["ap"] for o in outcomes if o["arm"]==arm and o["fold"]==1)}
    summary={"method":"nested source-group inner G02 early stopping, retrain on all outer-train, evaluate G04 once; ConvNeXt stage-2/3/4 avg+max pooling; ERM vs SAM; other OOF fold ranks fixed to incumbent for quota simulation","arch":ARCH,"head":"concatenate global average and max pooled features from reductions 8/16/32, LayerNorm, 512-unit GELU/dropout head","seed":SEED,"outer_fold":1,"inner_group":"G02","max_epochs":MAX_EPOCHS,"patience":PATIENCE,"group_names":names,"rho":RHO,"results":outcomes,"quota_comparison":quota,"incumbent_quota":quota_metrics(ycv,guard,incumbent,foldcv),"caveat":"only decision-critical G04 outer fold and one seed; quota result is a partial OOF simulation, not a leaderboard score"}
    (RESULTS/"pv_multiscale_pool_nested.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(RESULTS/"pv_multiscale_pool_nested_scores.npz",y=ycv,fold_ids=foldcv,**{f"{a}_fold1_color":score[a] for a in score})
    log({"stage":"complete","quota_comparison":quota,"incumbent_quota":summary["incumbent_quota"]})

if __name__=="__main__": main()
