"""Evaluate the open AnyThermal backbone on grouped, unlabeled-palette PV OOF.

All source data under C:\\AICUP_太陽面板 is read-only. Model weights, cached
features, logs, and metrics are kept under D:\\codextaiyang. The backbone is
loaded through Transformers' built-in Dinov2Model class; the remote repo's
custom Python code is not imported.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HOME", __import__("os").path.join(__import__("codex_paths").CODEX, "cache", "hf"))
os.environ.setdefault("HF_HUB_CACHE", __import__("os").path.join(__import__("codex_paths").CODEX, "cache", "hf", "hub"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
OUT = Path(__import__("codex_paths").CODEX)
MODEL_PATH = (
    OUT / "cache" / "hf" / "hub" / "models--theairlabcmu--AnyThermal"
    / "snapshots" / "76742480d895aa78754a705e3a798e565eb9ae14"
)
PALETTE_CACHE = OUT / "cache" / "pv_color_panel_views_v1.npz"
FEATURE_CACHE = OUT / "cache" / "anythermal_pv_panel_features_v1.npz"
RESULT = OUT / "results" / "anythermal_frozen_oof_v1.json"
LOG = OUT / "logs" / "anythermal_frozen_oof_v1.log"
sys.path.insert(0, str(WORK))
import hotspot_cls as H  # noqa: E402

INPUT_SIZE = (224, 154)  # H x W; preserve the 96:64 panel-crop aspect ratio.
BATCH_SIZE = 64
TARGET_RATE = 900 / 16377
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(1, 3, 1, 1)


def extract(model, X: np.ndarray) -> np.ndarray:
    """Return per-panel [CLS, patch-mean, patch-max] frozen descriptors."""
    chunks = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(X), BATCH_SIZE):
            raw = torch.from_numpy(np.asarray(X[start:start + BATCH_SIZE, 2], dtype=np.float32))
            xb = raw[:, None].repeat(1, 3, 1, 1).to("cuda", non_blocking=True)
            xb = F.interpolate(xb, size=INPUT_SIZE, mode="bilinear", align_corners=False)
            xb = (xb - MEAN) / STD
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                tokens = model(pixel_values=xb).last_hidden_state.float()
            cls = tokens[:, 0]
            patches = tokens[:, 1:]
            mean = patches.mean(dim=1)
            maxv = patches.max(dim=1).values
            z = torch.stack([cls, mean, maxv], dim=1)
            z = F.normalize(z, dim=-1)
            chunks.append(z.cpu().numpy().astype(np.float16))
            if start == 0 or (start // BATCH_SIZE + 1) % 80 == 0:
                print(f"features {min(start+BATCH_SIZE, len(X))}/{len(X)}", flush=True)
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3, 768), np.float16)


def quota_metrics(y: np.ndarray, score: np.ndarray) -> dict:
    y = np.asarray(y, dtype=np.uint8)
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(-score, kind="stable")
    k = max(1, min(len(y), int(round(len(y) * TARGET_RATE))))
    tp = int(y[order[:k]].sum())
    precision = tp / k
    recall = tp / max(int(y.sum()), 1)
    ap = float(H.auc(y, score))
    return {
        "n": int(len(y)), "positives": int(y.sum()), "quota_k": k,
        "tp_at_quota": tp, "precision_at_quota": precision,
        "recall_at_quota": recall,
        "f1_at_quota": 2 * precision * recall / max(precision + recall, 1e-12),
        "auc": ap,
    }


def feature_matrix(feat: np.ndarray, mode: str) -> np.ndarray:
    slots = {"cls": [0], "cls_mean": [0, 1], "all3": [0, 1, 2]}[mode]
    return np.asarray(feat[:, slots].reshape(len(feat), -1), dtype=np.float32)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment")
    if not (MODEL_PATH / "model.safetensors").is_file():
        raise FileNotFoundError(f"AnyThermal checkpoint not found in D-only HF cache: {MODEL_PATH}")

    Xg, y, ids = H.load_dataset()
    view = np.load(PALETTE_CACHE, allow_pickle=False)
    Xc, yc, idc = view["X_color"], view["y"], view["ids"]
    if not np.array_equal(y.astype(np.uint8), yc) or not np.array_equal(ids.astype(str), idc.astype(str)):
        raise RuntimeError("Grayscale and palette-derived crops do not align exactly")

    if FEATURE_CACHE.is_file():
        saved = np.load(FEATURE_CACHE, allow_pickle=False)
        fg, fc = saved["gray"], saved["pseudo_color"]
        if fg.shape != (len(Xg), 3, 768) or fc.shape != fg.shape:
            raise RuntimeError("Cached AnyThermal feature dimensions are unexpected")
        print(f"loaded feature cache {FEATURE_CACHE}", flush=True)
    else:
        from transformers import Dinov2Model
        torch.backends.cudnn.benchmark = True
        model = Dinov2Model.from_pretrained(str(MODEL_PATH), local_files_only=True).cuda().eval()
        print(f"loaded AnyThermal DINOv2 backbone: {sum(p.numel() for p in model.parameters()):,} params", flush=True)
        fg = extract(model, Xg)
        fc = extract(model, Xc)
        np.savez_compressed(FEATURE_CACHE, gray=fg, pseudo_color=fc, ids=ids.astype("U16"), y=y.astype(np.uint8))
        del model
        torch.cuda.empty_cache()
        print(f"saved features {FEATURE_CACHE}", flush=True)

    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    rows = []
    for fold in ("0", "1", "2"):
        val = np.isin(ids, foldmap[fold])
        tr = ~val
        if not int(y[val].sum()):
            continue
        row = {"fold": fold, "train_panels": int(tr.sum()), "val_panels": int(val.sum()),
               "val_hotspots": int(y[val].sum()), "modes": {}}
        for mode in ("cls", "cls_mean", "all3"):
            # Both true gray crops and their deterministic pseudo-color views are
            # labeled training views; folds are split by image ID to prevent leakage.
            xtr = np.concatenate([feature_matrix(fg[tr], mode), feature_matrix(fc[tr], mode)])
            ytr = np.concatenate([y[tr], y[tr]]).astype(np.uint8)
            xval = feature_matrix(fc[val], mode)
            scaler = StandardScaler()
            xtr = scaler.fit_transform(xtr)
            xval = scaler.transform(xval)
            for c in (0.01, 0.1, 1.0):
                clf = LogisticRegression(C=c, class_weight="balanced", solver="liblinear", max_iter=300)
                clf.fit(xtr, ytr)
                score = clf.decision_function(xval)
                row["modes"].setdefault(mode, {})[str(c)] = quota_metrics(y[val], score)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    summary = {
        "method": "AnyThermal (DINOv2-B/14 thermal student) frozen [CLS, patch-mean, patch-max] features + group-fold logistic heads",
        "model": "theairlabcmu/AnyThermal",
        "model_revision": "76742480d895aa78754a705e3a798e565eb9ae14",
        "model_license": "BSD-3-Clause-Clear",
        "features": str(FEATURE_CACHE),
        "validation": "group-held-out folds 0/1/2; train uses labeled grayscale plus palette-rendered views; validation is palette-rendered and unlabeled-domain-like",
        "quota_rate": TARGET_RATE,
        "folds": rows,
        "source_tree_read_only": str(SOURCE),
    }
    RESULT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {RESULT}", flush=True)


if __name__ == "__main__":
    LOG.parent.mkdir(parents=True, exist_ok=True)
    import contextlib
    with LOG.open("w", encoding="utf-8") as stream, contextlib.redirect_stdout(stream):
        main()
