"""Pilot ERM vs SAM vs DISAM on a nested scene-group holdout.

Outer fold 1 is never used to select checkpoints. Inner validation is sampled
by disjoint image IDs from the other outer-training folds. All source data is
read-only; outputs stay under D:\\codextaiyang.
"""
import json, math, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import cv2

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "pv_disam_pilot"
LOG = ROOT / "logs" / "pv_disam_pilot.log"
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
SEED = 23
OUTER = 1
EPOCHS = 8
BATCH = 64
LR = 1e-4
WD = 0.01
RHO = 0.05
DISAM_LAMBDA = 0.1
PATIENCE = 3
INNER_FRACTION = 0.15

for p in (RESULTS, MODELS, LOG.parent):
    p.mkdir(parents=True, exist_ok=True)
if LOG.exists():
    LOG.unlink()
sys.path.insert(0, str(WORK))
import hotspot_cls as H
sys.path.insert(0, str(ROOT / "src"))
import train_pv_palette_dg as palette
from eval_pv_group_crossfit_stack_oof import quota_metrics, rank01


def log(obj):
    line = json.dumps(obj, ensure_ascii=False)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def metrics(y, pred):
    y = np.asarray(y, np.uint8)
    pred = np.asarray(pred, np.float64)
    ap = float(palette.average_precision(y, pred)) if y.sum() else None
    return {"n": int(len(y)), "positives": int(y.sum()), "ap": ap,
            "bce": float(np.mean(-(y*np.log(np.clip(pred,1e-7,1)) + (1-y)*np.log(np.clip(1-pred,1e-7,1))))),
            "top_quota": int(y[np.argsort(-pred, kind="stable")[:max(1,round(len(y)*900/16377))]].sum())}


def make_inner_split(outer_train, ids, y, fold_ids):
    rng = np.random.default_rng(SEED + 9000)
    valid_ids = []
    image_has_pos = {im: bool(np.any(y[ids == im])) for im in np.unique(ids[outer_train])}
    for g in sorted(np.unique(fold_ids[outer_train]).tolist()):
        group_idx = outer_train[fold_ids[outer_train] == g]
        group_images = np.unique(ids[group_idx])
        for flag in (False, True):
            candidates = [im for im in group_images if image_has_pos[im] == flag]
            if len(candidates) < 2:
                continue
            n = min(len(candidates)-1, max(1, round(len(candidates)*INNER_FRACTION)))
            valid_ids.extend(rng.choice(candidates, n, replace=False).tolist())
    inner_val_mask = np.isin(ids[outer_train], valid_ids)
    inner_train, inner_val = outer_train[~inner_val_mask], outer_train[inner_val_mask]
    if not len(inner_val) or not y[inner_val].sum() or not y[inner_train].sum():
        raise RuntimeError("invalid inner split")
    if set(ids[inner_train]).intersection(set(ids[inner_val])):
        raise RuntimeError("image ID leakage in inner split")
    return inner_train, inner_val, sorted(set(valid_ids))


def balanced_batch(rng, train_idx, y, fold_ids, batch=BATCH):
    groups = sorted(np.unique(fold_ids[train_idx]).tolist())
    slots = [batch // len(groups)] * len(groups)
    for i in range(batch - sum(slots)):
        slots[i] += 1
    chosen = []
    for g, n in zip(groups, slots):
        pool = train_idx[fold_ids[train_idx] == g]
        pos, neg = pool[y[pool] == 1], pool[y[pool] == 0]
        if len(pos):
            np_ = max(1, round(n * 0.25))
            chosen.extend(rng.choice(pos, np_, replace=np_ > len(pos)).tolist())
            chosen.extend(rng.choice(neg, n-np_, replace=n-np_ > len(neg)).tolist())
        else:
            chosen.extend(rng.choice(neg, n, replace=n > len(neg)).tolist())
    rng.shuffle(chosen)
    return np.asarray(chosen, dtype=np.int64)


def group_losses(logits, targets, domains, loss_fn):
    per = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    ids = torch.unique(domains, sorted=True)
    losses = [per[domains == g].mean() for g in ids]
    return torch.stack(losses), per.mean()


def sam_perturb(model, rho):
    norms = []
    for p in model.parameters():
        if p.grad is not None:
            norms.append(torch.norm(p.grad.detach(), p=2))
    norm = torch.norm(torch.stack(norms), p=2).clamp_min(1e-12)
    eps = []
    for p in model.parameters():
        if p.grad is None:
            eps.append(None)
            continue
        e = p.grad.detach() * (rho / norm)
        p.data.add_(e)
        eps.append(e)
    return eps, float(norm.detach().cpu())


def sam_restore(model, eps):
    with torch.no_grad():
        for p, e in zip(model.parameters(), eps):
            if e is not None:
                p.sub_(e)


def infer(model, X):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), 384):
            xb = torch.from_numpy(np.asarray(X[s:s+384], np.float32)).to("cuda")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out.append(torch.sigmoid(model(xb).reshape(-1).float()).cpu().numpy())
    return np.concatenate(out)


def augment_view(x):
    """Apply palette augmentation with reflected, non-wrapping crop translation."""
    x = palette.augment_view(x)
    if random.random() < 0.5:
        h, w = x.shape[1:]
        dx = random.randint(-w // 10, w // 10)
        dy = random.randint(-h // 10, h // 10)
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        x = np.stack([
            cv2.warpAffine(ch, mat, (w, h), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101)
            for ch in x
        ]).astype(np.float32, copy=False)
    return x


def train_arm(arm, Xg, Xc, y, ids, fold_ids, train_idx, val_idx):
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    random.seed(SEED); np.random.seed(SEED)
    model = H.build_model(ARCH).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=LR*0.3, weight_decay=WD)
    batches = math.ceil(len(train_idx)/BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS*batches)
    # Avoid the original np.roll shift (which wraps the opposite crop edge).
    # A reflected translation is applied in augment_view for every arm.
    palette.H.AUG_EXTRA = "blur,contrast,zoom,sharp"
    best_ap, best_epoch, best_state, stale = -1.0, 0, None, 0
    history = []
    rng = np.random.default_rng(SEED + 500 + OUTER)
    log({"stage":"arm_start","arm":arm,"train_rows":len(train_idx),"train_pos":int(y[train_idx].sum()),
         "inner_val_rows":len(val_idx),"inner_val_pos":int(y[val_idx].sum()),"groups":sorted(np.unique(fold_ids[train_idx]).tolist())})

    for epoch in range(1, EPOCHS+1):
        model.train()
        epoch_ce, epoch_var, epoch_grad = [], [], []
        for _ in range(batches):
            ix = balanced_batch(rng, train_idx, y, fold_ids)
            xg = np.stack([augment_view(Xg[i]) for i in ix])
            xc = np.stack([augment_view(Xc[i]) for i in ix])
            xb = torch.from_numpy(np.concatenate([xg,xc])).to("cuda")
            yb = torch.from_numpy(np.tile(y[ix].astype(np.float32),2)).to("cuda")
            db = torch.from_numpy(np.tile(fold_ids[ix].astype(np.int64),2)).to("cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).reshape(-1).float()
            dloss, ce = group_losses(logits, yb, db, None)
            domvar = torch.var(dloss, unbiased=False) if len(dloss)>1 else ce.new_zeros(())
            cons = F.smooth_l1_loss(torch.sigmoid(logits[:len(ix)]), torch.sigmoid(logits[len(ix):]))
            base_loss = ce + 0.08*cons
            if arm == "erm":
                loss = base_loss
                loss.backward()
                gradnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.0).detach().cpu())
                opt.step()
            else:
                first = base_loss if arm == "sam" else (dloss.mean() + 0.08*cons - DISAM_LAMBDA*domvar)
                first.backward()
                eps, gradnorm = sam_perturb(model,RHO)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits2 = model(xb).reshape(-1).float()
                dloss2, ce2 = group_losses(logits2,yb,db,None)
                cons2 = F.smooth_l1_loss(torch.sigmoid(logits2[:len(ix)]),torch.sigmoid(logits2[len(ix):]))
                loss2 = ce2 + 0.08*cons2
                loss2.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.0)
                sam_restore(model,eps)
                opt.step()
                ce, domvar = ce2.detach(), domvar.detach()
            sched.step()
            epoch_ce.append(float(ce.detach().cpu()))
            epoch_var.append(float(domvar.detach().cpu()))
            epoch_grad.append(gradnorm)

        pred = infer(model, Xc[val_idx])
        vm = metrics(y[val_idx],pred)
        group_val = {}
        for g in sorted(np.unique(fold_ids[val_idx]).tolist()):
            m = fold_ids[val_idx] == g
            group_val[str(g)] = metrics(y[val_idx][m],pred[m])
        row = {"epoch":epoch,"train_ce":float(np.mean(epoch_ce)),"domain_loss_variance":float(np.mean(epoch_var)),
               "grad_norm":float(np.mean(epoch_grad)),"inner_validation":vm,"inner_validation_by_fold":group_val}
        history.append(row)
        log({"arm":arm,**row})
        if vm["ap"] is not None and vm["ap"] > best_ap:
            best_ap,best_epoch,stale=vm["ap"],epoch,0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale += 1
        if epoch >= 4 and stale >= PATIENCE:
            log({"stage":"early_stop","arm":arm,"epoch":epoch,"best_epoch":best_epoch,"best_inner_ap":best_ap})
            break
    if best_state is None:
        raise RuntimeError(f"no valid checkpoint selected for {arm}")
    ckpt=MODELS/f"{arm}_outer{OUTER}_best_inner.pt"
    torch.save(best_state,ckpt)
    model.load_state_dict(best_state)
    color=infer(model,Xc[fold_ids==OUTER])
    gray=infer(model,Xg[fold_ids==OUTER])
    out={"arm":arm,"checkpoint":str(ckpt),"best_epoch":best_epoch,"best_inner_ap":float(best_ap),
         "outer_color":metrics(y[fold_ids==OUTER],color),"outer_gray":metrics(y[fold_ids==OUTER],gray),"history":history}
    log({"stage":"outer_result","arm":arm,**{k:v for k,v in out.items() if k!="history"}})
    del model,opt,sched
    torch.cuda.empty_cache()
    return out,color,gray


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(8); torch.backends.cudnn.benchmark=True
    H.set_crop(64,96); H.set_margin(0)
    Xg,y,ids=H.load_dataset(); Xc,yc,idc=palette.load_color_views()
    y=y.astype(np.uint8); ids=ids.astype(str)
    if not np.array_equal(y,yc.astype(np.uint8)) or not np.array_equal(ids,idc.astype(str)):
        raise RuntimeError("gray/color alignment mismatch")
    foldmap=json.loads((WORK/"folds.json").read_text(encoding="utf-8"))
    fold_ids=np.full(len(y),255,np.uint8)
    for f,image_ids in foldmap.items(): fold_ids[np.isin(ids,image_ids)]=int(f)
    if np.any(fold_ids==255): raise RuntimeError("unassigned fold rows")
    outer_train=np.flatnonzero(fold_ids!=OUTER)
    inner_train,inner_val,inner_ids=make_inner_split(outer_train,ids,y,fold_ids)
    if set(ids[inner_train]) & set(ids[inner_val]): raise RuntimeError("inner image leakage")

    base=np.load(RESULTS/"pv_palette_incumbent_plus_context_oof_ranks.npz",allow_pickle=False)
    ref=np.load(RESULTS/"pv_size_conditional_rank_oof_features.npz",allow_pickle=False)
    base_idx=np.concatenate([np.flatnonzero(np.isin(ids,foldmap[f])) for f in ("0","1","2")])
    if not np.array_equal(y[base_idx],base["y"].astype(np.uint8)) or not np.array_equal(ids[base_idx],ref["ids"].astype(str)):
        raise RuntimeError("existing OOF rows do not align")

    results=[]; candidates={}
    for arm in ("erm","sam","disam"):
        out,color,gray=train_arm(arm,Xg,Xc,y,ids,fold_ids,inner_train,inner_val)
        results.append(out)
        scores=np.full(len(y),np.nan,np.float32)
        outer_ix=np.flatnonzero(fold_ids==OUTER)
        scores[outer_ix]=color
        candidates[arm]=scores

    valid=np.flatnonzero(fold_ids[base_idx]==OUTER)
    ycv=base["y"].astype(np.uint8); folds=ref["fold_ids"].astype(np.uint8)
    outer_oof=base_idx[valid]
    metrics_rows={}
    incumbent=base["incumbent_rank"].astype(np.float64)
    guard=base["claude_rank"].astype(np.float64)
    for arm,scores in candidates.items():
        # Preserve panel-row identity: image IDs repeat across many panel crops.
        idx_map={int(global_row):j for j,global_row in enumerate(base_idx)}
        model_pos=np.array([idx_map[int(i)] for i in outer_oof],dtype=int)
        candidate_rank=rank01(scores[outer_oof])
        blended=incumbent.copy()
        blended[model_pos]=0.95*incumbent[model_pos]+0.05*candidate_rank
        metrics_rows[arm]={"candidate_only_outer_ap":float(palette.average_precision(y[outer_oof],scores[outer_oof])),
                           "fixed_alpha_005_quota":quota_metrics(ycv,guard,blended,folds)}
    summary={"method":"nested inner-image holdout outer fold 1; group-balanced batch sampling; ERM vs ordinary SAM vs DISAM domain-loss variance penalty",
             "arch":ARCH,"outer_fold":OUTER,"inner_image_ids":len(inner_ids),"seed":SEED,"epochs_max":EPOCHS,
             "fixed_alpha":0.05,"sam_rho":RHO,"disam_lambda":DISAM_LAMBDA,"results":results,"quota_comparison":metrics_rows,
             "caveat":"single outer group and one seed pilot; not a candidate until full grouped CV and leaderboard test"}
    (RESULTS/"pv_disam_pilot.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(RESULTS/"pv_disam_pilot_scores.npz",fold_ids=fold_ids,**{f"{k}_outer_color":v for k,v in candidates.items()})
    log({"stage":"complete","summary":str(RESULTS/"pv_disam_pilot.json"),"quota_comparison":metrics_rows})


if __name__=="__main__":
    main()
