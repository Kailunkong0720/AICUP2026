"""Fixed-schedule grouped OOF optimizer comparison for AIDEA panel classification.

Compares ERM and SAM over the three positive-containing official folds. Checkpoint
selection is disabled: each model runs exactly nine epochs, and the final epoch is
evaluated. True acquisition groups G01-G12 drive balanced sampling and domain-loss
diagnostics; the official outer folds remain untouched until prediction.
"""
import csv, json, math, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import cv2

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
GROUP_CSV = SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv"
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "pv_optimizer_fixedcv"
LOG = ROOT / "logs" / "pv_optimizer_fixedcv.log"
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
SEED = 41
FOLDS = (0, 1, 2)
EPOCHS = 9
BATCH = 64
LR = 1e-4
WD = 0.01
RHO = 0.05
CONSISTENCY = 0.08

for p in (RESULTS, MODELS, LOG.parent):
    p.mkdir(parents=True, exist_ok=True)
if LOG.exists(): LOG.unlink()
sys.path.insert(0, str(WORK))
import hotspot_cls as H
sys.path.insert(0, str(ROOT / "src"))
import train_pv_palette_dg as palette
from eval_pv_group_crossfit_stack_oof import quota_metrics, rank01

def log(obj):
    line = json.dumps(obj, ensure_ascii=False)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f: f.write(line + "\n")

def metrics(y, pred):
    y = np.asarray(y, np.uint8); pred = np.asarray(pred, np.float64)
    p = np.clip(pred, 1e-7, 1-1e-7)
    return {"n": int(len(y)), "positives": int(y.sum()),
            "ap": float(palette.average_precision(y, pred)) if y.sum() else None,
            "bce": float(np.mean(-(y*np.log(p) + (1-y)*np.log(1-p))))}

def load_domain_ids(ids):
    with GROUP_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        mapping = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    missing = sorted(set(ids.tolist()) - set(mapping))
    if missing: raise RuntimeError(f"missing source groups for image IDs: {missing[:5]}")
    cats = sorted(set(mapping.values()))
    cat_to_int = {g:i for i,g in enumerate(cats)}
    return np.asarray([cat_to_int[mapping[i]] for i in ids], np.int16), cats

def balanced_batch(rng, train_idx, y, domains):
    groups = sorted(np.unique(domains[train_idx]).tolist())
    slots = [BATCH // len(groups)] * len(groups)
    for i in range(BATCH - sum(slots)): slots[i] += 1
    chosen = []
    for g, n in zip(groups, slots):
        pool = train_idx[domains[train_idx] == g]
        pos, neg = pool[y[pool] == 1], pool[y[pool] == 0]
        if len(pos):
            npos = max(1, round(n * 0.25))
            chosen.extend(rng.choice(pos, npos, replace=npos > len(pos)).tolist())
            chosen.extend(rng.choice(neg, n-npos, replace=n-npos > len(neg)).tolist())
        else:
            chosen.extend(rng.choice(neg, n, replace=n > len(neg)).tolist())
    rng.shuffle(chosen)
    return np.asarray(chosen, np.int64)

def group_losses(logits, target, domain):
    losses = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    groups = torch.unique(domain, sorted=True)
    per_group = torch.stack([losses[domain == g].mean() for g in groups])
    return per_group, losses.mean()

def perturb(model, rho):
    grad_norm = torch.norm(torch.stack([p.grad.detach().norm(2) for p in model.parameters() if p.grad is not None]), 2).clamp_min(1e-12)
    eps = []
    for p in model.parameters():
        if p.grad is None: eps.append(None); continue
        e = p.grad.detach() * (rho / grad_norm)
        p.data.add_(e); eps.append(e)
    return eps, float(grad_norm.detach().cpu())

def restore(model, eps):
    with torch.no_grad():
        for p,e in zip(model.parameters(), eps):
            if e is not None: p.sub_(e)

def augment_view(x):
    x = palette.augment_view(x)
    if random.random() < 0.5:
        h,w = x.shape[1:]
        mat = np.float32([[1,0,random.randint(-w//10,w//10)],[0,1,random.randint(-h//10,h//10)]])
        x = np.stack([cv2.warpAffine(ch,mat,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101) for ch in x]).astype(np.float32)
    return x

def infer(model, X):
    model.eval(); out=[]
    with torch.no_grad():
        for s in range(0,len(X),384):
            xb = torch.from_numpy(np.asarray(X[s:s+384],np.float32)).to("cuda")
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                out.append(torch.sigmoid(model(xb).reshape(-1).float()).cpu().numpy())
    return np.concatenate(out)

def train_fold(arm, fold, Xg, Xc, y, domains, fold_ids):
    run_seed = SEED + fold * 100
    torch.manual_seed(run_seed); torch.cuda.manual_seed_all(run_seed)
    random.seed(run_seed); np.random.seed(run_seed)
    tr = np.flatnonzero(fold_ids != fold); va = np.flatnonzero(fold_ids == fold)
    model = H.build_model(ARCH).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=LR*0.3, weight_decay=WD)
    batches = math.ceil(len(tr)/BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=LR,total_steps=EPOCHS*batches)
    rng = np.random.default_rng(run_seed + 700)
    history=[]
    log({"stage":"start","arm":arm,"fold":fold,"train_n":len(tr),"train_pos":int(y[tr].sum()),"val_n":len(va),"val_pos":int(y[va].sum()),"source_groups":sorted(set(int(x) for x in domains[tr]))})
    best_state=None
    for epoch in range(1,EPOCHS+1):
        model.train(); train_losses=[]; domain_vars=[]; grad_norms=[]
        for _ in range(batches):
            ix=balanced_batch(rng,tr,y,domains)
            xg=np.stack([augment_view(Xg[i]) for i in ix]); xc=np.stack([augment_view(Xc[i]) for i in ix])
            xb=torch.from_numpy(np.concatenate([xg,xc])).to("cuda")
            yb=torch.from_numpy(np.tile(y[ix].astype(np.float32),2)).to("cuda")
            db=torch.from_numpy(np.tile(domains[ix].astype(np.int64),2)).to("cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16): logits=model(xb).reshape(-1).float()
            dloss,ce=group_losses(logits,yb,db)
            domvar=torch.var(dloss,unbiased=False) if len(dloss)>1 else ce.new_zeros(())
            cons=F.smooth_l1_loss(torch.sigmoid(logits[:len(ix)]),torch.sigmoid(logits[len(ix):]))
            base=ce+CONSISTENCY*cons
            if arm=="erm":
                base.backward()
                gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.0).detach().cpu())
                opt.step()
            else:
                base.backward()
                eps,gn=perturb(model,RHO)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16): logits2=model(xb).reshape(-1).float()
                _,ce2=group_losses(logits2,yb,db)
                cons2=F.smooth_l1_loss(torch.sigmoid(logits2[:len(ix)]),torch.sigmoid(logits2[len(ix):]))
                loss2=ce2+CONSISTENCY*cons2
                loss2.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2.0)
                restore(model,eps); opt.step(); ce=ce2
            sched.step()
            train_losses.append(float(ce.detach().cpu())); domain_vars.append(float(domvar.detach().cpu())); grad_norms.append(gn)
        pred=infer(model,Xc[va]); vm=metrics(y[va],pred)
        row={"epoch":epoch,"train_bce":float(np.mean(train_losses)),"domain_loss_variance":float(np.mean(domain_vars)),"grad_norm":float(np.mean(grad_norms)),"outer_validation":vm}
        history.append(row); log({"arm":arm,"fold":fold,**row})
        if epoch==EPOCHS: best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    ckpt=MODELS/f"{arm}_fold{fold}_epoch{EPOCHS}.pt"; torch.save(best_state,ckpt)
    model.load_state_dict(best_state)
    pred=infer(model,Xc[va]); result={"arm":arm,"fold":fold,"epoch":EPOCHS,"checkpoint":str(ckpt),"outer_color":metrics(y[va],pred),"history":history}
    log({"stage":"fold_complete",**{k:v for k,v in result.items() if k!="history"}})
    del model,opt,sched; torch.cuda.empty_cache()
    return result,pred,va

def main():
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    torch.set_num_threads(8); torch.backends.cudnn.benchmark=True
    H.set_crop(64,96); H.set_margin(0)
    Xg,y,ids=H.load_dataset(); Xc,yc,idc=palette.load_color_views()
    y=y.astype(np.uint8); ids=ids.astype(str)
    if not np.array_equal(y,yc.astype(np.uint8)) or not np.array_equal(ids,idc.astype(str)): raise RuntimeError("gray/color alignment mismatch")
    foldmap=json.loads((WORK/"folds.json").read_text(encoding="utf-8"))
    fold_ids=np.full(len(y),255,np.uint8)
    for f,ims in foldmap.items(): fold_ids[np.isin(ids,ims)]=int(f)
    if np.any(fold_ids==255): raise RuntimeError("unassigned official fold rows")
    domains,domain_names=load_domain_ids(ids)
    palette.H.AUG_EXTRA="blur,contrast,zoom,sharp"
    base=np.load(RESULTS/"pv_palette_incumbent_plus_context_oof_ranks.npz",allow_pickle=False)
    ref=np.load(RESULTS/"pv_size_conditional_rank_oof_features.npz",allow_pickle=False)
    base_idx=np.concatenate([np.flatnonzero(np.isin(ids,foldmap[str(f)])) for f in FOLDS])
    if not np.array_equal(y[base_idx],base["y"].astype(np.uint8)) or not np.array_equal(ids[base_idx],ref["ids"].astype(str)): raise RuntimeError("existing OOF row alignment mismatch")
    global_to_pos={int(i):j for j,i in enumerate(base_idx)}
    ycv=base["y"].astype(np.uint8); folds=ref["fold_ids"].astype(np.uint8)
    incumbent=base["incumbent_rank"].astype(np.float64); guard=base["claude_rank"].astype(np.float64)
    scores={arm:np.full(len(base_idx),np.nan,np.float32) for arm in ("erm","sam")}; summaries=[]
    for arm in ("erm","sam"):
        for fold in FOLDS:
            row,pred,va=train_fold(arm,fold,Xg,Xc,y,domains,fold_ids)
            summaries.append(row)
            scores[arm][np.asarray([global_to_pos[int(i)] for i in va])]=pred
    quota={}
    for arm,raw in scores.items():
        if np.isnan(raw).any(): raise RuntimeError(f"incomplete OOF score array for {arm}")
        candidate=raw.copy()
        for f in FOLDS:
            m=folds==f
            candidate[m]=rank01(raw[m])
        blended=0.95*incumbent+0.05*candidate
        quota[arm]={"fixed_alpha_005_quota":quota_metrics(ycv,guard,blended,folds),"candidate_fold_ap":[metrics(y[fold_ids==f],np.asarray([raw[global_to_pos[int(i)]] for i in np.flatnonzero(fold_ids==f)]))["ap"] for f in FOLDS]}
    incumbent_metrics=quota_metrics(ycv,guard,incumbent,folds)
    summary={"method":"fixed 9 epochs, official outer folds 0/1/2, true source-group-balanced sampling, ERM vs SAM; no checkpoint selection","arch":ARCH,"seed":SEED,"epochs":EPOCHS,"groups":domain_names,"rho":RHO,"results":summaries,"quota_comparison":quota,"incumbent_quota":incumbent_metrics,"caveat":"three grouped OOF folds and one seed; leaderboard confirmation is still required"}
    (RESULTS/"pv_optimizer_fixedcv.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(RESULTS/"pv_optimizer_fixedcv_scores.npz",y=ycv,fold_ids=folds,**{f"{a}_color_oof":scores[a] for a in scores})
    log({"stage":"complete","summary":str(RESULTS/"pv_optimizer_fixedcv.json"),"quota_comparison":quota,"incumbent_quota":incumbent_metrics})

if __name__=="__main__": main()
