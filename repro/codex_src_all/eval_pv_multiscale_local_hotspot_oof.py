"""Evaluate a label-free, multi-scale local hot-point cue on AIDEA panel crops.

The cue uses local Gaussian residuals and white-top-hat responses at three
predeclared spatial scales, inspired by infrared point-target and panel-aware
background work. It is evaluated with the same protected-core/pool quota.
Source images/annotations are not modified.
"""
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE_WORK = Path(__import__("codex_paths").AICUP) / "work"
CACHE = ROOT / "cache" / "pv_color_panel_context_m30_v1.npz"
RESULTS = ROOT / "results"
RANKS = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
OUT_JSON = RESULTS / "pv_multiscale_local_hotspot_oof.json"
OUT_NPZ = RESULTS / "pv_multiscale_local_hotspot_oof_ranks.npz"
BLEND_ALPHA = 0.05


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def average_precision(y, score):
    order = np.argsort(-score, kind="stable")
    yy = y[order]
    if not yy.sum():
        return 0.0
    return float((np.cumsum(yy) / np.arange(1, len(yy) + 1) * yy).sum() / yy.sum())


def quota_result(y, guard, incumbent, candidate, fold_ids):
    quota = max(1, round(len(y) * 900 / 16377))
    core = min(quota, round(quota * 790 / 900))
    pool = min(len(y), max(core, round(len(y) * 1400 / 16377)))
    guard_order = np.argsort(-guard, kind="stable")
    core_idx = guard_order[:core]
    pool_idx = guard_order[core:pool]
    score = (1 - BLEND_ALPHA) * incumbent + BLEND_ALPHA * candidate
    rest = pool_idx[np.argsort(-score[pool_idx], kind="stable")[:quota-core]]
    chosen = np.r_[core_idx, rest]
    return {
        "tp": int(y[chosen].sum()), "quota": int(quota),
        "fold_tp": [int(y[chosen[fold_ids[chosen] == f]].sum()) for f in range(3)],
        "pool_swaps_vs_incumbent": int(len(np.setdiff1d(chosen, guard_order[:quota]))),
    }


def local_features(X):
    n = len(X)
    components = np.zeros((n, 7), dtype=np.float32)
    for i in range(n):
        # The crop includes 30% panel context. Use its center for local hot-point
        # responses, excluding the image border and most non-panel context.
        img = np.asarray(X[i, 1, 12:-12, 8:-8], dtype=np.float32)
        residual_q = []
        for sigma in (1.0, 2.0, 4.0):
            local_bg = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
            residual = np.maximum(img - local_bg, 0.0)
            residual_q.append(float(np.quantile(residual, 0.995)))
        tophat_q = []
        for size in (3, 7, 11):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
            tophat_q.append(float(np.quantile(tophat, 0.995)))
        components[i, :3] = residual_q
        components[i, 3:6] = tophat_q
        components[i, 6] = float(np.quantile(np.asarray(X[i, 2, 12:-12, 8:-8], dtype=np.float32), 0.995))
    return components


def main():
    data = np.load(CACHE, allow_pickle=False)
    X = data["X_color"]
    y0 = data["y"].astype(np.uint8)
    ids = data["ids"].astype(str)
    foldmap = json.loads((SOURCE_WORK / "folds.json").read_text(encoding="utf-8"))
    rank_data = np.load(RANKS, allow_pickle=False)
    y = rank_data["y"].astype(np.uint8)
    guard = rank_data["claude_rank"].astype(np.float64)
    incumbent = rank_data["incumbent_rank"].astype(np.float64)
    if len(y0) != len(X):
        raise RuntimeError("feature cache alignment failure")

    raw = local_features(X)
    fold_ids, labels, fold_rank_matrices = [], [], []
    for fi, fold in enumerate(("0", "1", "2")):
        m = np.isin(ids, foldmap[fold])
        fold_rank_matrices.append(np.column_stack([rank01(raw[m, j]) for j in range(raw.shape[1])]))
        fold_ids.append(np.full(int(m.sum()), fi, dtype=np.uint8))
        labels.append(y0[m])
    fold_ids = np.concatenate(fold_ids)
    labels = np.concatenate(labels)
    if not np.array_equal(labels, y):
        raise RuntimeError("multiscale feature rows do not align with incumbent OOF rows")
    feature_ranks = np.vstack(fold_rank_matrices)
    # One predeclared cue: equal-weight ranks across local bright residual scales
    # and white-top-hat scales. No labels are used to tune individual scales.
    cue = feature_ranks[:, :6].mean(axis=1)
    baseline = quota_result(y, guard, incumbent, incumbent, fold_ids)
    blended = quota_result(y, guard, incumbent, cue, fold_ids)
    ap_rows = [average_precision(y[fold_ids == f], cue[fold_ids == f]) for f in range(3)]
    result = {
        "method": "equal-rank ensemble of local positive Gaussian residual and white-top-hat responses at 3 predeclared scales",
        "n": int(len(y)), "positives": int(y.sum()), "blend_alpha": BLEND_ALPHA,
        "baseline_incumbent_quota": baseline,
        "cue_blended_quota": blended,
        "cue_only_ap_by_fold": ap_rows,
        "features": ["gaussian_residual_q995_sigma1", "gaussian_residual_q995_sigma2", "gaussian_residual_q995_sigma4", "white_tophat_q995_kernel3", "white_tophat_q995_kernel7", "white_tophat_q995_kernel11"],
        "limitations": "panel-level cue is not trained; target labels have no point masks; three acquisition groups and prior OOF iteration limit generalization claims",
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(OUT_NPZ, y=y, fold_ids=fold_ids, cue_rank=cue, component_ranks=feature_ranks)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
