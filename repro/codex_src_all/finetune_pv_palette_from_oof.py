"""Adapt the established OOF ConvNeXt classifier to the unlabeled-test palette.

The per-fold seed-0 Claude checkpoint is read-only and never overwritten.
All adapted checkpoints, caches, and logs are saved on D:\\codextaiyang.
"""
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
OUT = Path(__import__("codex_paths").CODEX)
CACHE = OUT / "cache" / "pv_color_panel_views_v1.npz"
RESULTS = OUT / "results"
MODELS = OUT / "models" / "pv_palette_ft"
MODELS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WORK))
import hotspot_cls as H

FOLDS = ("0", "1", "2")
BASELINE_TAG = os.environ.get("PV_BASE_TAG", "sw_lr1aug")
EPOCHS = int(os.environ.get("PV_FT_EPOCHS", "4"))
BATCH = 64
LR = float(os.environ.get("PV_FT_LR", "1e-5"))
CONSISTENCY = 0.05


def average_precision(y, s):
    y = np.asarray(y, dtype=np.int32)
    order = np.argsort(-np.asarray(s), kind="stable")
    ranked = y[order]
    if not ranked.sum():
        return 0.0
    return float((np.cumsum(ranked) / np.arange(1, len(ranked) + 1) * ranked).sum() / ranked.sum())


def metric(y, s):
    y = np.asarray(y, dtype=np.int32)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(-s, kind="stable")
    tp = np.cumsum(y[order])
    f1 = 2 * tp / np.maximum(np.arange(1, len(y) + 1) + y.sum(), 1)
    k = max(1, min(len(y), round(len(y) * (900 / 16377))))
    f1_quota = 2 * tp[k - 1] / max(k + int(y.sum()), 1)
    return {"ap": average_precision(y, s), "f1_best": float(f1.max()),
            "f1_test_quota": float(f1_quota), "n": int(len(y)),
            "positives": int(y.sum()), "quota_k": int(k)}


def predict(model, X, batch=384):
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(X), batch):
            xb = torch.from_numpy(np.asarray(X[start:start + batch], dtype=np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).squeeze(1)
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def augment_color(x):
    # Existing contrast/blur/scale/box-jitter augmentation plus test-palette gamma jitter.
    x = H.augment(x.astype(np.float32, copy=False))
    if random.random() < 0.8:
        raw = np.clip(x[2], 0, 1)
        raw = np.power(raw, random.uniform(0.7, 1.4))
        x[2] = raw
        local = raw - np.median(raw)
        x[1] = local / (np.abs(local).max() + 1e-3)
    return np.clip(x, -3, 3).astype(np.float32, copy=False)


def fit_fold(fold, Xg, Xc, y, ids, foldmap):
    seed = 123 + int(fold)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    val = np.isin(ids, foldmap[fold])
    tr_idx = np.flatnonzero(~val)
    val_idx = np.flatnonzero(val)
    baseline_name = f"of{fold}_{BASELINE_TAG}_s0"
    H.set_crop(64, 96)
    H.set_margin(0)
    model = H.load_classifier(baseline_name)
    opt = torch.optim.AdamW(model.parameters(), lr=LR * 0.3, weight_decay=0.01)
    steps = math.ceil(len(tr_idx) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * steps)
    pos, neg = tr_idx[y[tr_idx] == 1], tr_idx[y[tr_idx] == 0]
    weights = np.where(y[tr_idx] == 1, 8.0, 1.0).astype(np.float64)
    weights /= weights.sum()
    pos_weight = torch.tensor([len(neg) / max(len(pos), 1) / 4], device="cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    before = predict(model, Xc[val_idx])
    history = [{"epoch": 0, "loss": None, "pseudo_color": metric(y[val_idx], before)}]
    best_ap = history[0]["pseudo_color"]["ap"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(json.dumps({"fold": fold, "baseline": baseline_name, "epoch": 0,
                      "pseudo_color": history[0]["pseudo_color"]}, ensure_ascii=False), flush=True)

    H.AUG_EXTRA = "blur,shift,contrast,zoom,sharp"
    for epoch in range(EPOCHS):
        model.train()
        chosen = np.random.choice(tr_idx, size=len(tr_idx), replace=True, p=weights)
        total = 0.0
        for start in range(0, len(chosen), BATCH):
            ix = chosen[start:start + BATCH]
            xg = np.stack([augment_color(Xg[i]) for i in ix])
            xc = np.stack([augment_color(Xc[i]) for i in ix])
            xb = torch.from_numpy(np.concatenate([xg, xc])).cuda()
            yb = torch.from_numpy(y[ix].astype(np.float32)).cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).squeeze(1).float()
            lg, lc = logits[:len(ix)], logits[len(ix):]
            sup = 0.5 * (loss_fn(lg, yb) + loss_fn(lc, yb))
            cons = F.smooth_l1_loss(torch.sigmoid(lg), torch.sigmoid(lc))
            loss = sup + CONSISTENCY * cons
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(ix)
        pred = predict(model, Xc[val_idx])
        row = {"epoch": epoch + 1, "loss": total / len(chosen),
               "pseudo_color": metric(y[val_idx], pred)}
        history.append(row)
        print(json.dumps({"fold": fold, **row}, ensure_ascii=False), flush=True)
        if row["pseudo_color"]["ap"] > best_ap:
            best_ap = row["pseudo_color"]["ap"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    out = MODELS / f"pv_palette_ft_{BASELINE_TAG}_f{fold}_s0.pt"
    torch.save(best_state, out)
    final = metric(y[val_idx], predict(model, Xc[val_idx]))
    result = {"fold": fold, "baseline": baseline_name, "checkpoint": str(out),
              "best_epoch": max(history, key=lambda r: r["pseudo_color"]["ap"])["epoch"],
              "history": history, "best_pseudo_color": final}
    (RESULTS / f"pv_palette_ft_{BASELINE_TAG}_f{fold}_s0.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    return result


def main():
    Xg, y, ids = H.load_dataset()
    d = np.load(CACHE, allow_pickle=False)
    Xc, yc, idc = d["X_color"], d["y"], d["ids"]
    if not np.array_equal(y.astype(np.uint8), yc) or not np.array_equal(ids.astype(str), idc.astype(str)):
        raise RuntimeError("gray and pseudo-color views do not align")
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    rows = [fit_fold(fold, Xg, Xc, y, ids, foldmap) for fold in FOLDS]
    out = RESULTS / f"pv_palette_ft_{BASELINE_TAG}_cv.json"
    out.write_text(json.dumps({"method": f"low-learning-rate palette fine-tuning from per-fold Claude seed-0 OOF {BASELINE_TAG}",
                               "epochs": EPOCHS, "lr": LR, "consistency": CONSISTENCY,
                               "folds": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
