"""Frequency-aware palette DG experiment inspired by recent thermal PV work.

The model sees the existing three thermal/intensity channels plus a derived
high-frequency residual channel. The residual is recomputed after each image
augmentation. No source files are modified; C: is read-only and all outputs are
written to D:.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
OUT = Path(__import__("codex_paths").CODEX)
VIEW_CACHE = OUT / "cache" / "pv_color_panel_views_v1.npz"
MODELS = OUT / "models" / "pv_frequency_dg"
RESULTS = OUT / "results"
LOG = OUT / "logs" / "pv_frequency_dg_cv.log"
CV_RESULT = RESULTS / "pv_frequency_dg_cv.json"
OOF_PRED = RESULTS / "pv_frequency_dg_oof_scores.npz"
sys.path.insert(0, str(WORK))
import hotspot_cls as H  # noqa: E402

ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
FOLDS = ("0", "1", "2")
SEED = 31
EPOCHS = 12
BATCH = 64
LR = 8e-5
CONSISTENCY = 0.08
TARGET_RATE = 900 / 16377


def make_frequency(x3: np.ndarray) -> np.ndarray:
    raw = np.asarray(x3[2], dtype=np.float32)
    low = cv2.GaussianBlur(raw, (0, 0), 1.2)
    return np.clip((raw - low) / 0.08, -3.0, 3.0).astype(np.float32)


def augment_view(x: np.ndarray) -> np.ndarray:
    # Apply the source augmentation to the original channels, then derive the
    # frequency residual from the augmented intensity so channels stay aligned.
    x3 = H.augment(np.asarray(x[:3], dtype=np.float32).copy())
    return np.concatenate([x3, make_frequency(x3)[None]], axis=0)


def build_model() -> nn.Module:
    model = H.build_model(ARCH)
    first_name, old = next((n, m) for n, m in model.named_modules()
                           if isinstance(m, nn.Conv2d) and m.in_channels == 3)
    parts = first_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    new = nn.Conv2d(
        4, old.out_channels, old.kernel_size, old.stride, old.padding,
        old.dilation, old.groups, old.bias is not None, old.padding_mode,
    )
    with torch.no_grad():
        new.weight[:, :3].copy_(old.weight)
        new.weight[:, 3].zero_()  # preserve the pretrained RGB function at step 0
        if old.bias is not None:
            new.bias.copy_(old.bias)
    setattr(parent, parts[-1], new)
    return model


def predict(model: nn.Module, X: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    first = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
    needs_frequency = first.in_channels == 4
    output = []
    with torch.inference_mode():
        for start in range(0, len(X), batch):
            arr = np.asarray(X[start:start + batch], dtype=np.float32)
            if needs_frequency and arr.shape[1] == 3:
                freq = np.stack([make_frequency(x) for x in arr])[:, None]
                arr = np.concatenate([arr, freq], axis=1)
            xb = torch.from_numpy(arr).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).squeeze(1)
            output.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(output) if output else np.zeros(0, np.float32)


def rank01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def metrics(y: np.ndarray, score: np.ndarray) -> dict:
    y = np.asarray(y, dtype=np.uint8)
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(-score, kind="stable")
    k = max(1, min(len(y), int(round(len(y) * TARGET_RATE))))
    tp = int(y[order[:k]].sum())
    precision = tp / k
    recall = tp / max(int(y.sum()), 1)
    sorted_y = y[order]
    precision_curve = np.cumsum(sorted_y) / np.arange(1, len(y) + 1)
    ap = float((precision_curve * sorted_y).sum() / max(int(y.sum()), 1))
    return {"n": int(len(y)), "positives": int(y.sum()), "quota_k": k,
            "tp_at_quota": tp, "precision_at_quota": precision,
            "recall_at_quota": recall,
            "f1_at_quota": 2 * precision * recall / max(precision + recall, 1e-12),
            "average_precision": ap}


def baseline_oof(fold: str, X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    scores, names = [], []
    for tag in ("sw_lr1aug", "sw_cslr1", "sw_lr1augc", "sw_lr1augz", "sw_lr1augs"):
        for seed in (0, 1):
            name = f"of{fold}_{tag}_s{seed}"
            weight = WORK / "runs" / f"hotspot_cls_{name}.pt"
            if not weight.is_file():
                continue
            H.set_crop(64, 96)
            H.set_margin(0)
            model = H.load_classifier(name)
            scores.append(predict(model, X[:, :3]))
            names.append(name)
            del model
            torch.cuda.empty_cache()
    if not scores:
        raise FileNotFoundError(f"No existing OOF baseline models found for fold {fold}")
    return np.mean([rank01(p) for p in scores], axis=0), names


def train_fold(fold: str, Xg: np.ndarray, Xc: np.ndarray, y: np.ndarray,
               ids: np.ndarray, foldmap: dict) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    va = np.isin(ids, foldmap[fold])
    tr = ~va
    train_ix = np.flatnonzero(tr)
    val_ix = np.flatnonzero(va)
    pos = train_ix[y[train_ix] == 1]
    neg = train_ix[y[train_ix] == 0]
    if not len(pos) or not len(neg) or not int(y[va].sum()):
        raise RuntimeError(f"invalid fold {fold}: train+={len(pos)} val+={int(y[va].sum())}")

    H.AUG_EXTRA = "blur,shift,contrast,zoom,sharp"
    model = build_model().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR * 0.3, weight_decay=0.01)
    steps = math.ceil(len(train_ix) / BATCH)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR, total_steps=EPOCHS * steps)
    pos_w = torch.tensor([len(neg) / max(len(pos), 1) / 4.0], device="cuda")
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    weights = np.where(y[train_ix] == 1, 8.0, 1.0).astype(np.float64)
    weights /= weights.sum()
    baseline, baseline_names = baseline_oof(fold, Xc[val_ix])
    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    history = []
    print(f"fold={fold} train={len(train_ix)} (+{len(pos)}) val={len(val_ix)} (+{int(y[va].sum())})", flush=True)

    for epoch in range(EPOCHS):
        model.train()
        chosen = np.random.choice(train_ix, size=len(train_ix), replace=True, p=weights)
        total = 0.0
        for start in range(0, len(chosen), BATCH):
            ix = chosen[start:start + BATCH]
            xg = np.stack([augment_view(Xg[i]) for i in ix])
            xc = np.stack([augment_view(Xc[i]) for i in ix])
            xb = torch.from_numpy(np.concatenate([xg, xc])).cuda()
            y0 = torch.from_numpy(y[ix].astype(np.float32)).cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).squeeze(1).float()
            lg, lc = logits[:len(ix)], logits[len(ix):]
            loss = 0.5 * (loss_fn(lg, y0) + loss_fn(lc, y0))
            loss += CONSISTENCY * F.smooth_l1_loss(torch.sigmoid(lg), torch.sigmoid(lc))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach()) * len(ix)

        pred = predict(model, Xc[val_ix])
        pred_rank = rank01(pred)
        own = metrics(y[val_ix], pred_rank)
        blended = metrics(y[val_ix], 0.9 * baseline + 0.1 * pred_rank)
        row = {"epoch": epoch + 1, "loss": total / len(chosen),
               "frequency_model": own, "baseline": metrics(y[val_ix], baseline),
               "baseline_plus_10pct_frequency": blended}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        # Select the checkpoint by the competition-like fixed quota, not AP.
        if blended["f1_at_quota"] > best_f1:
            best_f1 = blended["f1_at_quota"]
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("No model checkpoint was selected")
    MODELS.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, MODELS / f"pv_frequency_dg_f{fold}_s{SEED}_bestquota.pt")
    model.load_state_dict(best_state)
    frequency_pred = rank01(predict(model, Xc[val_ix]))
    result = {"fold": fold, "seed": SEED, "best_epoch": best_epoch,
              "history": history, "best_frequency_model": metrics(y[val_ix], frequency_pred),
              "baseline": metrics(y[val_ix], baseline),
              "baseline_plus_10pct_frequency": metrics(y[val_ix], 0.9 * baseline + 0.1 * frequency_pred),
              "baseline_models": baseline_names, "val_indices": val_ix.tolist()}
    del model
    torch.cuda.empty_cache()
    return result, val_ix, baseline, frequency_pred


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment")
    torch.backends.cudnn.benchmark = True
    Xg, y, ids = H.load_dataset()
    views = np.load(VIEW_CACHE, allow_pickle=False)
    Xc, yc, idc = views["X_color"], views["y"], views["ids"]
    if not np.array_equal(y.astype(np.uint8), yc) or not np.array_equal(ids.astype(str), idc.astype(str)):
        raise RuntimeError("Gray and palette-rendered crops are not aligned; stopping")
    if Xg.shape[1:] != (3, 96, 64) or Xc.shape[1:] != (3, 96, 64):
        raise RuntimeError(f"Unexpected crop shapes: {Xg.shape} / {Xc.shape}")
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    results = []
    y_oof, baseline_oof, frequency_oof = [], [], []
    for fold in FOLDS:
        row, ix, base, freq = train_fold(fold, Xg, Xc, y, ids, foldmap)
        results.append(row)
        y_oof.append(y[ix])
        baseline_oof.append(base)
        frequency_oof.append(freq)

    y_all = np.concatenate(y_oof)
    base_all = np.concatenate(baseline_oof)
    freq_all = np.concatenate(frequency_oof)
    summary = {
        "method": "ConvNeXt-Tiny palette DG plus a recomputed Laplacian/DoG high-frequency residual channel; rank blend selection uses the official-like target quota",
        "paper_motivation": "SolarIR-DETR (Scientific Reports 2026) uses a high/low-frequency split for thermal PV hotspot morphology; this is a lightweight panel-classification adaptation, not a reproduction of its detector",
        "validation": "group-held-out folds 0/1/2; gray and synthetic palette views from the same labeled train panels; no image-ID overlap between train/validation",
        "arch": ARCH, "seed": SEED, "epochs": EPOCHS, "lr": LR, "batch_per_view": BATCH,
        "frequency_sigma": 1.2, "frequency_scale": 0.08,
        "target_rate": TARGET_RATE,
        "pooled_baseline": metrics(y_all, base_all),
        "pooled_frequency_only": metrics(y_all, freq_all),
        "pooled_baseline_plus_10pct_frequency": metrics(y_all, 0.9 * base_all + 0.1 * freq_all),
        "folds": [{k: v for k, v in row.items() if k != "val_indices"} for row in results],
        "source_tree_read_only": str(SOURCE),
    }
    CV_RESULT.parent.mkdir(parents=True, exist_ok=True)
    CV_RESULT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(OOF_PRED, y=y_all, baseline=base_all, frequency=freq_all)
    print(json.dumps({k: summary[k] for k in ("pooled_baseline", "pooled_frequency_only", "pooled_baseline_plus_10pct_frequency")}, ensure_ascii=False), flush=True)
    print(f"saved {CV_RESULT}", flush=True)


if __name__ == "__main__":
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("w", encoding="utf-8") as stream, contextlib.redirect_stdout(stream):
        main()
