"""Nested full-OOF test of same-image pairwise ranking plus BCE."""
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
MODELS=ROOT/"models"/"pv_nested_group_pairwise_rotation_aug_s52"
LOG=ROOT/"logs"/"pv_nested_group_pairwise_rotation_aug_s52.log"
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
    """Apply one sampled quarter-turn to the entire batch so tensor shapes align."""
    k=int(rng.choice(4,p=[0.4,0.2,0.2,0.2]))
    if k:
        xg=np.rot90(xg,k=k,axes=(2,3)).copy()
        xc=np.rot90(xc,k=k,axes=(2,3)).copy()
    return xg,xc,k

def infer(model,X):
    model.eval(); out=[]
    with torch.no_grad():
        for s in range(0,len(X),384):
            xb=torch.from_numpy(np.asarray(X[s:s+384],np.float32)).to("cuda")
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16): out.append(torch.sigmoid(model(xb).reshape(-1).float()).cpu().numpy())
    return np.concatenate(out)

def fit(arm,fold,stage,train_idx,y,domains,ids,Xg,Xc,epochs,val_idx=None):
    seed=SEED+fold*100+(0 if stage=="inner" else 1000)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed); np.random.seed(seed)
    model=H.build_model(ARCH).to("cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=LR*0.3,weight_decay=WD)
    batches=math.ceil(len(train_idx)/BATCH)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=LR,total_steps=epochs*batches)
    rng=np.random.default_rng(seed+17)
    pair_pools=make_pair_pools(train_idx,y,domains,ids)
    best_ap=-1.0; best_epoch=0; best_state=None; stale=0; history=[]
    for ep in range(1,epochs+1):
        model.train(); trloss=[]; pairlosses=[]; domvars=[]; gnorms=[]; rotation_counts=[0,0,0,0]
        for _ in range(batches):
            pair_idx=balanced_pairs(rng,pair_pools); ix=pair_idx.reshape(-1)
            xg=np.stack([augment(Xg[i]) for i in ix]); xc=np.stack([augment(Xc[i]) for i in ix])
            xg,xc,rotation_k=rotate_batch_views(xg,xc,rng)
            rotation_counts[rotation_k]+=1
            xb=torch.from_numpy(np.concatenate([xg,xc])).to("cuda")
            yb=torch.from_numpy(np.tile(y[ix].astype(np.float32),2)).to("cuda")
            db=torch.from_numpy(np.tile(domains[ix].astype(np.int64),2)).to("cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16): z=model(xb).reshape(-1).float()
            dg,ce=losses(z,yb,db); var=torch.var(dg,unbiased=False) if len(dg)>1 else ce.new_zeros(())
            cons=F.smooth_l1_loss(torch.sigmoid(z[:len(ix)]),torch.sigmoid(z[len(ix):]))
            pr=pairwise_loss(z,len(ix)); base=ce+PAIRWISE_WEIGHT*pr+CONSISTENCY*cons
            if arm=="erm":
                base.backward(); gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.0).detach().cpu()); opt.step()
            else:
                base.backward(); eps,gn=perturb(model); opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16): z2=model(xb).reshape(-1).float()
                _,ce2=losses(z2,yb,db); cons2=F.smooth_l1_loss(torch.sigmoid(z2[:len(ix)]),torch.sigmoid(z2[len(ix):]))
                pr2=pairwise_loss(z2,len(ix)); (ce2+PAIRWISE_WEIGHT*pr2+CONSISTENCY*cons2).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2.0)
                restore(model,eps); opt.step(); ce=ce2
            sched.step(); trloss.append(float(ce.detach().cpu())); pairlosses.append(float(pr.detach().cpu())); domvars.append(float(var.detach().cpu())); gnorms.append(gn)
        row={"epoch":ep,"train_bce":float(np.mean(trloss)),"train_pairwise_loss":float(np.mean(pairlosses)),"domain_loss_variance":float(np.mean(domvars)),"grad_norm":float(np.mean(gnorms)),"rotation_batch_counts_k0_k1_k2_k3":rotation_counts}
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
    base_idx=np.concatenate([np.flatnonzero(np.isin(ids,fmap[str(f)])) for f in OOF_FOLDS])
    if not np.array_equal(y[base_idx],base["y"].astype(np.uint8)) or not np.array_equal(ids[base_idx],ref["ids"].astype(str)): raise RuntimeError("OOF alignment mismatch")
    posmap={int(r):j for j,r in enumerate(base_idx)}; ycv=base["y"].astype(np.uint8); foldcv=ref["fold_ids"].astype(np.uint8)
    incumbent=base["incumbent_rank"].astype(np.float64); guard=base["claude_rank"].astype(np.float64)
    score={a:np.full(len(base_idx),np.nan,np.float32) for a in ("erm",)}; outcomes=[]
    for arm in ("erm",):
        for fold in FOLDS:
            outer_train=np.flatnonzero(fold_ids!=fold); outer_val=np.flatnonzero(fold_ids==fold)
            inner_fold=INNER_FOLD[fold]
            group_name=f"fold{inner_fold}"
            inner_val=outer_train[fold_ids[outer_train]==inner_fold]
            inner_train=np.setdiff1d(outer_train,inner_val,assume_unique=True)
            if not len(inner_val) or not y[inner_val].sum() or not y[inner_train].sum(): raise RuntimeError(f"invalid nested split fold={fold} group={group_name}")
            log({"stage":"split","arm":arm,"fold":fold,"inner_group":group_name,"inner_train_n":len(inner_train),"inner_train_pos":int(y[inner_train].sum()),"inner_val_n":len(inner_val),"inner_val_pos":int(y[inner_val].sum()),"outer_n":len(outer_val),"outer_pos":int(y[outer_val].sum())})
            m,opt,sch,sel=fit(arm,fold,"inner",inner_train,y,domains,ids,Xg,Xc,MAX_EPOCHS,inner_val)
            best_epoch=sel["best_epoch"]; del m,opt,sch; torch.cuda.empty_cache()
            fm,fo,fs,final=fit(arm,fold,"final",outer_train,y,domains,ids,Xg,Xc,best_epoch,None)
            pred=infer(fm,Xc[outer_val]); score[arm][np.asarray([posmap[int(i)] for i in outer_val])]=pred
            out={"arm":arm,"fold":fold,"inner_group":group_name,"selected_epoch":best_epoch,"inner_best_ap":sel["best_inner_ap"],"inner_history":sel["history"],"final_history":final["history"],"outer_color":metrics(y[outer_val],pred)}
            outcomes.append(out); log({"stage":"outer_complete","arm":arm,"fold":fold,"selected_epoch":best_epoch,"inner_best_ap":sel["best_inner_ap"],"outer_color":out["outer_color"]})
            del fm,fo,fs; torch.cuda.empty_cache()
    raw=score["erm"].astype(np.float64)
    if np.isnan(raw).any(): raise RuntimeError("incomplete nested OOF scores")
    rank=np.empty_like(raw)
    for f in FOLDS:
        ix=foldcv==f; rank[ix]=rank01(raw[ix])
    from scipy.stats import rankdata
    def average_rank_by_fold(values):
        out=np.empty_like(values,dtype=np.float64)
        for f in FOLDS:
            m=foldcv==f; out[m]=(rankdata(values[m],method="average")-1)/max(m.sum()-1,1)
        return out
    aug_rank=average_rank_by_fold(raw)
    prior_files=[
        RESULTS/"pv_nested_group_pairwise_full_oof_scores.npz",
        RESULTS/"pv_nested_group_pairwise_full_oof_seed48_scores.npz",
        RESULTS/"pv_nested_group_pairwise_full_oof_seed49_scores.npz",
        RESULTS/"pv_nested_group_pairwise_ckptbce_seed51_scores.npz",
    ]
    prior_ranks=[]
    for path in prior_files:
        z=np.load(path,allow_pickle=False)
        if not np.array_equal(z["y"].astype(np.uint8),ycv) or not np.array_equal(z["fold_ids"].astype(np.uint8),foldcv):
            raise RuntimeError(f"prior pairwise OOF order mismatch: {path.name}")
        prior_ranks.append(average_rank_by_fold(z["erm_color_oof"].astype(np.float64)))
    prior_rank=np.mean(prior_ranks,axis=0)
    quota=round(len(ycv)*900/16377); core=round(quota*790/900); pool=round(len(ycv)*1400/16377)
    def select(score):
        order=np.argsort(-guard,kind="stable"); available=order[core:pool]
        return np.r_[order[:core],available[np.argsort(-score[available],kind="stable")[:quota-core]]]
    incumbent_selected=select(incumbent)
    def partial(score):
        full=select(score)
        add=np.setdiff1d(full,incumbent_selected); rem=np.setdiff1d(incumbent_selected,full)
        add=add[np.argsort(-score[add],kind="stable")]; rem=rem[np.argsort(score[rem],kind="stable")]
        k=min(17,len(add),len(rem))
        chosen=np.r_[np.setdiff1d(incumbent_selected,rem[:k]),add[:k]]
        return {"tp":int(ycv[chosen].sum()),"quota":int(len(chosen)),"fold_tp":[int(ycv[chosen[foldcv[chosen]==f]].sum()) for f in FOLDS],"supported_swaps":int(len(add)),"kept_swaps":k}
    ref_score=.743*incumbent+.257*prior_rank
    aug_score=.743*incumbent+.257*aug_rank
    ensemble_score=.743*incumbent+.257*.5*(prior_rank+aug_rank)
    policies={"prior_four_seed_identity":partial(ref_score),"rotation_aug_replaces_pairwise":partial(aug_score),"equal_mean_prior_plus_rotation_aug":partial(ensemble_score)}
    summary={"method":"nested group OOF of same-image pairwise BCE model with batch-level random 0/90/180/270-degree rotations; compare replacement and equal-mean ensemble under the alpha0.257/top17 policy","arch":ARCH,"seed":SEED,"rotation_probabilities":[.4,.2,.2,.2],"inner_fold_by_outer_fold":{str(k):f"fold{v}" for k,v in INNER_FOLD.items()},"max_epochs":MAX_EPOCHS,"patience":PATIENCE,"pairwise_weight":PAIRWISE_WEIGHT,"pair_batch":PAIR_BATCH,"group_names":names,"outer_results":outcomes,"fixed_policy_oof":policies,"caveat":"three positive-bearing broad folds; OOF proxies screen the augmentation and cannot establish leaderboard gain"}
    json_out=RESULTS/"pv_nested_group_pairwise_rotation_aug_s52.json"
    score_out=RESULTS/"pv_nested_group_pairwise_rotation_aug_s52_scores.npz"
    json_out.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(score_out,y=ycv,fold_ids=foldcv,erm_color_oof=raw,erm_rank_oof=aug_rank,prior_four_seed_rank=prior_rank,rotation_aug_score=aug_score,equal_mean_score=ensemble_score)
    log({"stage":"complete","fixed_policy_oof":policies,"summary":str(json_out)})

if __name__=="__main__": main()
