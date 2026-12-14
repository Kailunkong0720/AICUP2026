"""Nested group OOF screen of unified feature-style projection (ConstStyle-inspired)."""
import csv, json, math, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import cv2

ROOT=Path(__import__("codex_paths").CODEX)
SOURCE=Path(__import__("codex_paths").AICUP)
WORK=SOURCE/"work"
GROUP_CSV=SOURCE/"SolarDefectDataset_supplement"/"train_groups.csv"
RESULTS=ROOT/"results"
MODELS=ROOT/"models"/"pv_nested_group_conststyle_seed56"
LOG=ROOT/"logs"/"pv_nested_group_conststyle_seed56.log"
ARCH="timm:convnext_tiny.fb_in22k_ft_in1k"
SEED=52
FOLDS=(0,1,2)
OOF_FOLDS=(0,1,2)
INNER_FOLD={0:2,1:2,2:1}
MAX_EPOCHS=9
PATIENCE=3
BATCH=64
LR=1e-4
WD=0.01
RHO=0.05
CONSISTENCY=0.08
PAIRWISE_WEIGHT=0.5
PAIR_BATCH=32
STYLE_STAGE=0
STYLE_TRAIN_STRENGTH=0.5
STYLE_INFER_STRENGTH=0.5
STYLE_EMA=0.9

for p in (RESULTS,MODELS,LOG.parent): p.mkdir(parents=True,exist_ok=True)
if LOG.exists(): LOG.unlink()
sys.path.insert(0,str(WORK))
import hotspot_cls as H
sys.path.insert(0,str(ROOT/"src"))
import train_pv_palette_dg as palette
from eval_pv_group_crossfit_stack_oof import quota_metrics,rank01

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

def make_pair_pools(idx,y,domains,ids):
    pools={}
    for g in sorted(np.unique(domains[idx]).tolist()):
        domain_idx=idx[domains[idx]==g]; records=[]
        for image_id in np.unique(ids[domain_idx]):
            rows=domain_idx[ids[domain_idx]==image_id]
            pos=rows[y[rows]==1]; neg=rows[y[rows]==0]
            if len(pos) and len(neg): records.append((pos,neg))
        if records: pools[int(g)]=records
    if not pools: raise RuntimeError("training split has no same-image positive/negative pairs")
    return pools

def balanced_pairs(rng,pools):
    groups=sorted(pools); slots=[PAIR_BATCH//len(groups)]*len(groups)
    for i in range(PAIR_BATCH-sum(slots)): slots[i]+=1
    pairs=[]
    for g,n in zip(groups,slots):
        records=pools[g]
        for _ in range(n):
            pos,neg=records[int(rng.integers(len(records)))]
            pairs.append((int(rng.choice(pos)),int(rng.choice(neg))))
    return np.asarray(pairs,np.int64)

def pairwise_loss(logits,n_panels):
    n_pairs=n_panels//2
    z_gray=logits[:n_panels].reshape(n_pairs,2)
    z_color=logits[n_panels:].reshape(n_pairs,2)
    gray=F.softplus(z_gray[:,1]-z_gray[:,0]).mean()
    color=F.softplus(z_color[:,1]-z_color[:,0]).mean()
    return 0.5*(gray+color)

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

def rotate_batch_views(xg,xc,rng):
    k=int(rng.choice(4,p=[0.4,0.2,0.2,0.2]))
    if k:
        xg=np.rot90(xg,k=k,axes=(2,3)).copy()
        xc=np.rot90(xc,k=k,axes=(2,3)).copy()
    return xg,xc,k

class UnifiedStyle:
    """Per-stream running Gaussian over feature means/stds; no validation data updates."""
    def __init__(self):
        self.stats=[None,None]
        self.training_strength=STYLE_TRAIN_STRENGTH
        self.inference_strength=STYLE_INFER_STRENGTH
        self.single_stream=False
        self.calls=0; self.applied=0
    def snapshot(self):
        return [{k:v.detach().clone() for k,v in s.items()} if s is not None else None for s in self.stats]
    def load(self,state):
        self.stats=[{k:v.detach().clone() for k,v in s.items()} if s is not None else None for s in state]
    def reset_counts(self): self.calls=0; self.applied=0
    @torch.no_grad()
    def _update(self,x,key):
        # x is N,C,H,W; summarize per-example channel means and standard deviations.
        xf=x.detach().float()
        mu=xf.mean(dim=(2,3)); sd=xf.var(dim=(2,3),unbiased=False).clamp_min(1e-8).sqrt()
        obs={"mu_mean":mu.mean(0),"mu_std":mu.std(0,unbiased=False),
             "sd_mean":sd.mean(0),"sd_std":sd.std(0,unbiased=False)}
        old=self.stats[key]
        if old is None: self.stats[key]={k:v.clone() for k,v in obs.items()}
        else:
            for k,v in obs.items(): self.stats[key][k].mul_(STYLE_EMA).add_(v,alpha=1-STYLE_EMA)
    def _project(self,x,key,strength,random_target):
        x=x.float(); mu=x.mean(dim=(2,3),keepdim=True)
        sd=x.var(dim=(2,3),unbiased=False,keepdim=True).clamp_min(1e-8).sqrt()
        stats=self.stats[key]
        if stats is None: return x
        if random_target:
            # Draw target styles from the running unified Gaussian, clipping extreme draws.
            mu_t=stats["mu_mean"]+torch.randn_like(stats["mu_mean"])*stats["mu_std"]
            sd_t=stats["sd_mean"]+torch.randn_like(stats["sd_mean"])*stats["sd_std"]
            sd_t=sd_t.clamp_min(1e-4)
        else:
            mu_t=stats["mu_mean"]
            sd_t=stats["sd_mean"].clamp_min(1e-4)
        mu_t=mu_t.view(1,-1,1,1).to(x.device,x.dtype)
        sd_t=sd_t.view(1,-1,1,1).to(x.device,x.dtype)
        mu_out=mu.lerp(mu_t,strength); sd_out=sd.lerp(sd_t,strength)
        return (x-mu)/sd*sd_out+mu_out
    def __call__(self,module,inputs,output):
        self.calls+=1
        if not module.training and self.single_stream:
            return self._project(output,1,self.inference_strength,False).to(output.dtype)
        if output.ndim!=4 or output.shape[0]%2: return output
        half=output.shape[0]//2
        streams=(output[:half],output[half:])
        if module.training:
            out=[]
            for key,x in enumerate(streams):
                self._update(x,key)
                if random.random()<0.75:
                    self.applied+=1
                    out.append(self._project(x,key,self.training_strength,True))
                else: out.append(x.float())
            return torch.cat(out,dim=0).to(output.dtype)
        # Eval transforms only toward a prototype computed from the current training fold.
        return torch.cat([self._project(x,key,self.inference_strength,False) for key,x in enumerate(streams)],dim=0).to(output.dtype)

def infer(model,X):
    model.eval(); out=[]
    style=getattr(model,"_unified_style",None)
    if style is not None: style.single_stream=True
    with torch.no_grad():
        for s in range(0,len(X),384):
            xb=torch.from_numpy(np.asarray(X[s:s+384],np.float32)).to("cuda")
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16): out.append(torch.sigmoid(model(xb).reshape(-1).float()).cpu().numpy())
    if style is not None: style.single_stream=False
    return np.concatenate(out)

def fit(arm,fold,stage,train_idx,y,domains,ids,Xg,Xc,epochs,val_idx=None):
    seed=SEED+fold*100+(0 if stage=="inner" else 1000)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed); np.random.seed(seed)
    model=H.build_model(ARCH).to("cuda")
    style=UnifiedStyle(); model._unified_style=style; hook=model.stages[STYLE_STAGE].register_forward_hook(style)
    opt=torch.optim.AdamW(model.parameters(),lr=LR*0.3,weight_decay=WD)
    batches=math.ceil(len(train_idx)/BATCH)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=LR,total_steps=epochs*batches)
    rng=np.random.default_rng(seed+17)
    pair_pools=make_pair_pools(train_idx,y,domains,ids)
    best_ap=-1.0; best_epoch=0; best_state=None; best_style=None; stale=0; history=[]
    for ep in range(1,epochs+1):
        model.train(); style.reset_counts(); trloss=[]; pairlosses=[]; domvars=[]; gnorms=[]; rotation_counts=[0,0,0,0]
        for _ in range(batches):
            pair_idx=balanced_pairs(rng,pair_pools); ix=pair_idx.reshape(-1)
            xg=np.stack([augment(Xg[i]) for i in ix]); xc=np.stack([augment(Xc[i]) for i in ix])
            xg,xc,rotation_k=rotate_batch_views(xg,xc,rng); rotation_counts[rotation_k]+=1
            xb=torch.from_numpy(np.concatenate([xg,xc])).to("cuda")
            yb=torch.from_numpy(np.tile(y[ix].astype(np.float32),2)).to("cuda")
            db=torch.from_numpy(np.tile(domains[ix].astype(np.int64),2)).to("cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16): z=model(xb).reshape(-1).float()
            dg,ce=losses(z,yb,db); var=torch.var(dg,unbiased=False) if len(dg)>1 else ce.new_zeros(())
            cons=F.smooth_l1_loss(torch.sigmoid(z[:len(ix)]),torch.sigmoid(z[len(ix):]))
            pr=pairwise_loss(z,len(ix)); base=ce+PAIRWISE_WEIGHT*pr+CONSISTENCY*cons
            base.backward(); gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.0).detach().cpu()); opt.step()
            sched.step(); trloss.append(float(ce.detach().cpu())); pairlosses.append(float(pr.detach().cpu())); domvars.append(float(var.detach().cpu())); gnorms.append(gn)
        row={"epoch":ep,"train_bce":float(np.mean(trloss)),"train_pairwise_loss":float(np.mean(pairlosses)),"domain_loss_variance":float(np.mean(domvars)),"grad_norm":float(np.mean(gnorms)),"rotation_batch_counts_k0_k1_k2_k3":rotation_counts,"conststyle_applied_stream_rate":style.applied/max(1,style.calls*2)}
        if val_idx is not None:
            pv=infer(model,Xc[val_idx]); vm=metrics(y[val_idx],pv); row["inner_validation"]=vm
            if vm["ap"] is not None and vm["ap"]>best_ap:
                best_ap=vm["ap"]; best_epoch=ep; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; best_style=style.snapshot(); stale=0
            else: stale+=1
        history.append(row); log({"stage":stage,"arm":arm,"fold":fold,**row})
        if val_idx is not None and ep>=4 and stale>=PATIENCE:
            log({"stage":"early_stop","arm":arm,"fold":fold,"epoch":ep,"best_epoch":best_epoch,"best_inner_ap":best_ap}); break
    if val_idx is not None:
        if best_state is None: raise RuntimeError("no inner checkpoint selected")
        model.load_state_dict(best_state); style.load(best_style)
        torch.save({"model":best_state,"style":best_style},MODELS/f"{arm}_fold{fold}_inner_best.pt")
        ret={"best_epoch":best_epoch,"best_inner_ap":float(best_ap),"history":history}
    else:
        ret={"final_epoch":epochs,"history":history}
        torch.save({"model":model.state_dict(),"style":style.snapshot()},MODELS/f"{arm}_fold{fold}_final_epoch{epochs}.pt")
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
    base_idx=np.concatenate([np.flatnonzero(np.isin(ids,fmap[str(f)])) for f in OOF_FOLDS])
    if not np.array_equal(y[base_idx],base["y"].astype(np.uint8)) or not np.array_equal(ids[base_idx],ref["ids"].astype(str)): raise RuntimeError("OOF alignment mismatch")
    posmap={int(r):j for j,r in enumerate(base_idx)}; ycv=base["y"].astype(np.uint8); foldcv=ref["fold_ids"].astype(np.uint8)
    incumbent=base["incumbent_rank"].astype(np.float64); guard=base["claude_rank"].astype(np.float64)
    score={a:np.full(len(base_idx),np.nan,np.float32) for a in ("erm",)}; outcomes=[]
    for arm in ("erm",):
        for fold in FOLDS:
            outer_train=np.flatnonzero(fold_ids!=fold); outer_val=np.flatnonzero(fold_ids==fold)
            inner_fold=INNER_FOLD[fold]; inner_val=outer_train[fold_ids[outer_train]==inner_fold]
            inner_train=np.setdiff1d(outer_train,inner_val,assume_unique=True)
            if not len(inner_val) or not y[inner_val].sum() or not y[inner_train].sum(): raise RuntimeError(f"invalid nested split fold={fold}")
            log({"stage":"split","arm":arm,"fold":fold,"inner_group":f"fold{inner_fold}","inner_train_n":len(inner_train),"inner_train_pos":int(y[inner_train].sum()),"inner_val_n":len(inner_val),"inner_val_pos":int(y[inner_val].sum()),"outer_n":len(outer_val),"outer_pos":int(y[outer_val].sum())})
            m,opt,sch,sel=fit(arm,fold,"inner",inner_train,y,domains,ids,Xg,Xc,MAX_EPOCHS,inner_val)
            best_epoch=sel["best_epoch"]; del m,opt,sch; torch.cuda.empty_cache()
            fm,fo,fs,final=fit(arm,fold,"final",outer_train,y,domains,ids,Xg,Xc,best_epoch,None)
            pred=infer(fm,Xc[outer_val]); score[arm][np.asarray([posmap[int(i)] for i in outer_val])]=pred
            out={"arm":arm,"fold":fold,"inner_group":f"fold{inner_fold}","selected_epoch":best_epoch,"inner_best_ap":sel["best_inner_ap"],"inner_history":sel["history"],"final_history":final["history"],"outer_color":metrics(y[outer_val],pred)}
            outcomes.append(out); log({"stage":"outer_complete","arm":arm,"fold":fold,"selected_epoch":best_epoch,"inner_best_ap":sel["best_inner_ap"],"outer_color":out["outer_color"]})
            del fm,fo,fs; torch.cuda.empty_cache()
    raw=score["erm"].astype(np.float64)
    if np.isnan(raw).any(): raise RuntimeError("incomplete nested OOF scores")
    from scipy.stats import rankdata
    def average_rank_by_fold(values):
        out=np.empty_like(values,dtype=np.float64)
        for f in FOLDS:
            m=foldcv==f; out[m]=(rankdata(values[m],method="average")-1)/max(m.sum()-1,1)
        return out
    aug_rank=average_rank_by_fold(raw)
    prior_files=[RESULTS/"pv_nested_group_pairwise_full_oof_scores.npz",RESULTS/"pv_nested_group_pairwise_full_oof_seed48_scores.npz",RESULTS/"pv_nested_group_pairwise_full_oof_seed49_scores.npz",RESULTS/"pv_nested_group_pairwise_ckptbce_seed51_scores.npz"]
    prior_ranks=[]
    for path in prior_files:
        z=np.load(path,allow_pickle=False)
        if not np.array_equal(z["y"].astype(np.uint8),ycv) or not np.array_equal(z["fold_ids"].astype(np.uint8),foldcv): raise RuntimeError(f"prior pairwise OOF order mismatch: {path.name}")
        prior_ranks.append(average_rank_by_fold(z["erm_color_oof"].astype(np.float64)))
    prior_rank=np.mean(prior_ranks,axis=0)
    quota=round(len(ycv)*900/16377); core=round(quota*790/900); pool=round(len(ycv)*1400/16377)
    def select(score):
        order=np.argsort(-guard,kind="stable"); available=order[core:pool]
        return np.r_[order[:core],available[np.argsort(-score[available],kind="stable")[:quota-core]]]
    incumbent_selected=select(incumbent)
    def partial(score):
        full=select(score); add=np.setdiff1d(full,incumbent_selected); rem=np.setdiff1d(incumbent_selected,full)
        add=add[np.argsort(-score[add],kind="stable")]; rem=rem[np.argsort(score[rem],kind="stable")]
        k=min(17,len(add),len(rem)); chosen=np.r_[np.setdiff1d(incumbent_selected,rem[:k]),add[:k]]
        return {"tp":int(ycv[chosen].sum()),"quota":int(len(chosen)),"fold_tp":[int(ycv[chosen[foldcv[chosen]==f]].sum()) for f in FOLDS],"supported_swaps":int(len(add)),"kept_swaps":k}
    policies={"rotation_aug_reference":partial(.743*incumbent+.257*prior_rank),"conststyle_replaces_rotation_aug":partial(.743*incumbent+.257*aug_rank),"blend_rotation_and_conststyle":partial(.743*incumbent+.257*.5*(prior_rank+aug_rank))}
    summary={"method":"nested group OOF of paired-view ConvNeXt Tiny with same-image BCE+pairwise, rotation augmentation, and ConstStyle-inspired per-stream unified feature-style Gaussian projection at stage 0; randomly draw training styles and partially project eval styles toward fold-train prototypes","paper":"ConstStyle: Robust Domain Generalization with Unified Style Transformation, ICCV 2025","paper_url":"https://openaccess.thecvf.com/content/ICCV2025/html/Tran_ConstStyle_Robust_Domain_Generalization_with_Unified_Style_Transformation_ICCV_2025_paper.html","official_code":"https://github.com/nduongw/ConstStyle","arch":ARCH,"seed":SEED,"style_stage":STYLE_STAGE,"train_projection_strength":STYLE_TRAIN_STRENGTH,"eval_projection_strength":STYLE_INFER_STRENGTH,"style_ema":STYLE_EMA,"inner_fold_by_outer_fold":{str(k):f"fold{v}" for k,v in INNER_FOLD.items()},"max_epochs":MAX_EPOCHS,"patience":PATIENCE,"pairwise_weight":PAIRWISE_WEIGHT,"pair_batch":PAIR_BATCH,"group_names":names,"outer_results":outcomes,"fixed_policy_oof":policies,"caveat":"ConstStyle is adapted to a small thermal two-view problem; all style statistics are updated from the current training fold only. Nested source-group OOF is an internal screen and does not establish leaderboard performance."}
    json_out=RESULTS/"pv_nested_group_conststyle_seed56.json"; score_out=RESULTS/"pv_nested_group_conststyle_seed56_scores.npz"
    json_out.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(score_out,y=ycv,fold_ids=foldcv,erm_color_oof=raw,erm_rank_oof=aug_rank,prior_four_seed_rank=prior_rank,rotation_aug_score=.743*incumbent+.257*prior_rank,conststyle_score=.743*incumbent+.257*aug_rank,blend_score=.743*incumbent+.257*.5*(prior_rank+aug_rank))
    log({"stage":"complete","fixed_policy_oof":policies,"summary":str(json_out)})

if __name__=="__main__": main()
