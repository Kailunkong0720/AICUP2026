"""OOF evaluation of source-free test-time adaptation for palette-domain PV panels.

Reads the source tree under C: without invoking any caching function. All new
files are written under D:\\codextaiyang. Adaptation uses only unlabeled
held-out pseudo-color crops; labels are accessed only after adaptation for
scoring.
"""
import os
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import json, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
OUT = Path(__import__("codex_paths").CODEX)
CACHE = OUT / "cache" / "pv_color_panel_views_v1.npz"
MODEL_DIR = OUT / "models" / "pv_palette_dg"
RESULTS = OUT / "results"
LOGS = OUT / "logs"
for p in (RESULTS, LOGS): p.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WORK))
import hotspot_cls as H

ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
FOLDS = ("0", "1", "2")
BASE_TAGS = ("sw_lr1aug", "sw_cslr1", "sw_lr1augc", "sw_lr1augz", "sw_lr1augs")
BASE_SEEDS = (0, 1)
TEST_RATE = 900 / 16377
TEST_N = 16377
DEVICE = "cuda"


def rank01(x):
    x = np.asarray(x)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x)-1, 1)


def metrics(y, score, rate=TEST_RATE):
    y = np.asarray(y, dtype=np.int32)
    s = np.asarray(score, dtype=np.float64)
    k = max(1, min(len(y), int(round(len(y)*rate))))
    idx = np.argsort(-s, kind="stable")[:k]
    tp = int(y[idx].sum())
    p = tp / k
    r = tp / max(int(y.sum()), 1)
    f1 = 2*p*r/max(p+r, 1e-12)
    order = np.argsort(-s, kind="stable")
    ranked = y[order]
    prec = np.cumsum(ranked) / np.arange(1, len(y)+1)
    ap = float((prec*ranked).sum()/max(int(y.sum()), 1))
    return {"n": len(y), "positives": int(y.sum()), "quota_k": k,
            "tp_at_quota": tp, "precision_at_quota": p, "recall_at_quota": r,
            "f1_at_quota": f1, "average_precision": ap}


def predict(model, x, batch=384):
    model.eval()
    vals=[]
    with torch.no_grad():
        for st in range(0, len(x), batch):
            xb=torch.as_tensor(np.asarray(x[st:st+batch], dtype=np.float32), device=DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z=model(xb).squeeze(1)
            vals.append(torch.sigmoid(z.float()).cpu().numpy())
    return np.concatenate(vals) if vals else np.zeros(0, dtype=np.float32)


def configure_adaptation(model, mode):
    for p in model.parameters(): p.requires_grad_(False)
    trainable=[]
    for name, module in model.named_modules():
        is_ln=isinstance(module, (nn.LayerNorm,)) or type(module).__name__ == "LayerNorm2d"
        if is_ln and (mode == "all_ln" or name == "head.norm"):
            for p in module.parameters(recurse=False):
                if p.ndim == 1:
                    p.requires_grad_(True); trainable.append(p)
    if mode == "head_ln_fc":
        for p in model.head.fc.parameters():
            p.requires_grad_(True); trainable.append(p)
    if not trainable: raise RuntimeError(f"no trainable params for {mode}")
    return trainable


def adapt_unlabeled(model, x, mode, epochs=2, lr=1e-5, batch=192, seed=401):
    """Entropy minimization plus a quota prior; no labels enter this function."""
    params=configure_adaptation(model, mode)
    opt=torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng=np.random.default_rng(seed)
    prior=TEST_RATE
    model.eval()
    history=[]
    for ep in range(epochs):
        order=rng.permutation(len(x))
        losses=[]; means=[]
        for st in range(0, len(order), batch):
            ix=order[st:st+batch]
            xb=torch.as_tensor(np.asarray(x[ix], dtype=np.float32), device=DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z=model(xb).squeeze(1).float()
            p=torch.sigmoid(z).clamp(1e-5, 1-1e-5)
            ent=-(p*torch.log(p)+(1-p)*torch.log1p(-p)).mean()
            # Match only the known competition-wide output quota, not target labels.
            quota=(p.mean()-prior).square()
            loss=ent + 4.0*quota
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu())); means.append(float(p.mean().detach().cpu()))
        history.append({"epoch": ep+1, "loss": float(np.mean(losses)), "mean_pred": float(np.mean(means))})
    return history


def protected_select(y, base_rank, new_rank, protect_n, pool_n, quota_rate=TEST_RATE, weight=0.25):
    n=len(y)
    quota=max(1, min(n, int(round(n*quota_rate))))
    protect=max(0, min(quota, int(round(n*protect_n/TEST_N))))
    pool=max(quota, min(n, int(round(n*pool_n/TEST_N))))
    base_order=np.argsort(-base_rank, kind="stable")
    selected=list(base_order[:protect])
    avail=base_order[protect:pool]
    mixed=(1-weight)*base_rank+weight*new_rank
    extra=max(0, quota-protect)
    selected.extend(avail[np.argsort(-mixed[avail], kind="stable")[:extra]])
    tp=int(np.asarray(y)[selected].sum())
    positives=max(int(np.asarray(y).sum()), 1)
    prec=tp/max(len(selected),1); rec=tp/positives
    return {"protect_target_panels": protect_n, "pool_target_panels": pool_n,
            "quota_k": quota, "protected_k": protect, "pool_k": pool,
            "tp_at_quota": tp, "precision_at_quota": prec,
            "recall_at_quota": rec, "f1_at_quota": 2*prec*rec/max(prec+rec,1e-12)}


def main():
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    H.set_crop(64, 96); H.set_margin(0)
    d=np.load(CACHE, allow_pickle=False)
    x=d["X_color"].astype(np.float16, copy=False)
    y=d["y"].astype(np.uint8, copy=False)
    ids=d["ids"].astype(str)
    foldmap=json.loads((WORK/"folds.json").read_text(encoding="utf-8"))
    if len(y)!=len(ids) or len(x)!=len(y): raise RuntimeError("invalid D-only cache")
    records=[]; packed=[]
    print(f"Loaded read-only color validation cache n={len(y)} positives={int(y.sum())}; source writes disabled", flush=True)
    for fold in FOLDS:
        idx=np.flatnonzero(np.isin(ids, foldmap[fold]))
        if not int(y[idx].sum()): continue
        cp=MODEL_DIR/f"pv_palette_dg_f{fold}_s23_bestap.pt"
        model=H.build_model(ARCH).to(DEVICE)
        model.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
        pdg=predict(model, x[idx])
        baseline=[]; names=[]
        for tag in BASE_TAGS:
            for seed in BASE_SEEDS:
                name=f"of{fold}_{tag}_s{seed}"
                if not (WORK/"runs"/f"hotspot_cls_{name}.pt").is_file(): continue
                H.set_crop(64,96); H.set_margin(0)
                b=H.load_classifier(name)
                baseline.append(predict(b, x[idx])); names.append(name)
                del b; torch.cuda.empty_cache()
        if not baseline: raise RuntimeError(f"No baseline models for fold {fold}")
        br=np.mean([rank01(v) for v in baseline], axis=0)
        pr=rank01(pdg)
        row={"fold":fold,"n":len(idx),"positives":int(y[idx].sum()),"baseline_models":names,
             "baseline":metrics(y[idx],br),"pdg":metrics(y[idx],pr),
             "blend25":metrics(y[idx],0.75*br+0.25*pr),"protected_pdg":[]}
        for protect in (600,700,800,850):
            row["protected_pdg"].append(protected_select(y[idx],br,pr,protect,1400))

        # TTA is run only on unlabeled x[idx]; score labels are applied after adaptation.
        for mode in ("head_ln_fc","all_ln"):
            for lr in (1e-5,):
                adapted=H.build_model(ARCH).to(DEVICE)
                adapted.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
                hist=adapt_unlabeled(adapted, x[idx], mode, epochs=1, lr=lr,
                                     batch=384, seed=401+int(fold)*13+int(lr*1e7))
                pta=predict(adapted,x[idx]); tr=rank01(pta)
                row.setdefault("tta",[]).append({"mode":mode,"lr":lr,"history":hist,
                    "metrics":metrics(y[idx],tr),"blend25":metrics(y[idx],0.75*br+0.25*tr),
                    "protected_pdg":protected_select(y[idx],br,tr,800,1400)})
                # Save only D-local OOF scores and adapted weights for audit/reuse.
                row["tta"][-1]["weights_path"] = str(RESULTS/f"pv_palette_tta_v2_f{fold}_{mode}_lr{lr:.0e}.pt")
                torch.save({k:v.detach().cpu() for k,v in adapted.state_dict().items()}, row["tta"][-1]["weights_path"])
                del adapted; torch.cuda.empty_cache()
        packed.append({"fold":fold,"indices":idx,"y":y[idx],"base_rank":br,
                       "pdg_rank":pr,"raw_pdg":pdg})
        records.append(row)
        del model; torch.cuda.empty_cache()
        print(json.dumps(row,ensure_ascii=False),flush=True)

    out={"experiment":"LayerNorm/head source-free TTA with fixed output quota prior",
         "validation":"image-group held-out folds; model sees only unlabeled synthetic-palette inputs during adaptation",
         "source_tree_read_only":str(SOURCE),"target_rate":TEST_RATE,
         "folds":records,
         "warning":"Fold-level results are primary; pooled cross-fold rankings are not trusted because fold score scales differ."}
    path=RESULTS/"pv_palette_tta_protected_oof_v2.json"
    path.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    # Save per-fold predictions for independent selection-policy analysis.
    np.savez_compressed(OUT/"cache"/"pv_palette_tta_protected_oof_v2_scores.npz",
        **{f"{r['fold']}_{k}":v for r in packed for k,v in r.items() if k!="fold"})
    print(f"Saved {path}",flush=True)

if __name__=="__main__": main()

