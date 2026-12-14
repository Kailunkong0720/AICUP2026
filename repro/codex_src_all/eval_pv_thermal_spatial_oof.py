"""OOF test of localized thermal-tail geometry as a residual ranking signal."""
import json
from pathlib import Path

import numpy as np


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
CACHE = ROOT / "cache" / "pv_color_panel_views_v1.npz"
RANKS = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
RATE, CORE_SHARE, POOL_SHARE = 900 / 16377, 790 / 900, 1400 / 16377
FOLDS = ("0", "1", "2")


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def select(y, guard, incumbent, score, fold_ids):
    k = max(1, round(len(y) * RATE))
    core = min(k, round(k * CORE_SHARE))
    pool = max(core, min(len(y), round(len(y) * POOL_SHARE)))
    order = np.argsort(-guard, kind="stable")
    avail = order[core:pool]
    selected = np.r_[order[:core], avail[np.argsort(-score[avail], kind="stable")[:k-core]]]
    return {"tp": int(y[selected].sum()), "quota": int(k),
            "fold_tp": [int(y[selected[fold_ids[selected] == f]].sum()) for f in range(3)],
            "swaps_vs_core": int(len(selected) - core)}


def extract(g):
    """g is N x H x W float32. Use the upper thermal tail and its 2-D layout."""
    n, h, w = g.shape
    q50, q95, q99, q995 = np.quantile(g, [0.50, 0.95, 0.99, 0.995], axis=(1, 2))
    std = g.std(axis=(1, 2)) + 1e-5
    peak = (q995 - q50) / std
    upper99 = (q99 - q50) / std
    tail = np.maximum(g - q95[:, None, None], 0.0)
    total = tail.sum(axis=(1, 2)) + 1e-6
    yy = np.arange(h, dtype=np.float32)[None, :, None]
    xx = np.arange(w, dtype=np.float32)[None, None, :]
    cx = (tail * xx).sum(axis=(1, 2)) / total
    cy = (tail * yy).sum(axis=(1, 2)) / total
    dx = xx - cx[:, None, None]
    dy = yy - cy[:, None, None]
    vx = (tail * dx * dx).sum(axis=(1, 2)) / total
    vy = (tail * dy * dy).sum(axis=(1, 2)) / total
    cov = (tail * dx * dy).sum(axis=(1, 2)) / total
    trace = vx + vy + 1e-6
    disc = np.sqrt(np.maximum((vx - vy) ** 2 + 4 * cov ** 2, 0))
    eig1 = (trace + disc) * 0.5
    eig2 = np.maximum((trace - disc) * 0.5, 1e-6)
    radius = np.sqrt(trace) / np.sqrt(h * h + w * w)
    elongation = (eig1 - eig2) / (eig1 + eig2 + 1e-6)

    # Summarize upper-tail mass over 8x8 cells. This tolerates a few pixels of
    # crop jitter and is much less sensitive to palette quantization than CCL.
    ph = (-h) % 8
    if ph:
        tail = np.pad(tail, ((0, 0), (0, ph), (0, 0)))
    grid = tail.reshape(n, (h + ph) // 8, 8, w // 8, 8).sum(axis=(2, 4))
    p = grid / (grid.sum(axis=(1, 2), keepdims=True) + 1e-6)
    concentration = p.max(axis=(1, 2))
    entropy = -(p * np.log(p + 1e-8)).sum(axis=(1, 2)) / np.log(p.shape[1] * p.shape[2])
    rowmass = tail.sum(axis=2) / (total[:, None])
    colmass = tail.sum(axis=1) / (total[:, None])
    row_peak, col_peak = rowmass.max(axis=1), colmass.max(axis=1)
    return {
        "hot_peak": peak,
        "upper99": upper99,
        "tail_grid_concentration": concentration,
        "tail_grid_entropy_low": 1 - entropy,
        "tail_radius_low": 1 - radius,
        "tail_elongation": elongation,
        "tail_row_concentration": row_peak,
        "tail_col_concentration": col_peak,
        "tail_line_mass": np.maximum(row_peak, col_peak),
    }


def main():
    cache = np.load(CACHE, allow_pickle=False)
    X, y0, ids = cache["X_color"], cache["y"].astype(np.uint8), cache["ids"].astype(str)
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    ranks = np.load(RANKS, allow_pickle=False)
    y = ranks["y"].astype(np.uint8)
    guard = ranks["claude_rank"].astype(np.float64)
    incumbent = ranks["incumbent_rank"].astype(np.float64)
    context = ranks["context_rank"].astype(np.float64)
    fold_ids = np.concatenate([np.full(np.isin(ids, foldmap[f]).sum(), i, dtype=np.uint8)
                               for i, f in enumerate(FOLDS)])
    if len(fold_ids) != len(y):
        raise RuntimeError("fold panel count does not match saved OOF rank scores")

    raw_by_fold = []
    labels_by_fold = []
    for f in FOLDS:
        m = np.isin(ids, foldmap[f])
        chunks = []
        for start in range(0, int(m.sum()), 512):
            # Extract only channel 2 and discard the crop warp boundary.
            batch = np.asarray(X[m, 2, 4:-4, 4:-4][start:start+512], dtype=np.float32)
            chunks.append(extract(batch))
        merged = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        raw_by_fold.append(merged)
        labels_by_fold.append(y0[m])
    y_check = np.concatenate(labels_by_fold)
    if not np.array_equal(y, y_check):
        raise RuntimeError("OOF fold ordering or labels do not align")

    names = list(raw_by_fold[0])
    feature_ranks = {name: np.concatenate([rank01(d[name]) for d in raw_by_fold]) for name in names}
    baseline = select(y, guard, incumbent, incumbent, fold_ids)
    hot_peak = feature_ranks["hot_peak"]
    result = {"method": "label-free within-panel upper-tail spatial distribution features; group-held-out pseudo-color OOF",
              "n": int(len(y)), "positives": int(y.sum()), "baseline_incumbent": baseline,
              "feature_residuals": {}, "multi_signal_blends": {},
              "limitations": "OOF proxy only; candidates compared under protected-790, pool-1400 and global 900/16377 quota"}
    for name, feat in feature_ranks.items():
        result["feature_residuals"][name] = {
            str(a): select(y, guard, incumbent, (1-a)*incumbent + a*feat, fold_ids)
            for a in (0.02, 0.05, 0.10, 0.20)
        }
        # Add each spatial signal as a restrained residual to the already
        # investigated 10% context + 10% hot-peak blend.
        result["multi_signal_blends"][name] = {}
        for sw in (0.02, 0.05, 0.10):
            base_w = 1.0 - 0.10 - 0.10 - sw
            s = base_w*incumbent + 0.10*context + 0.10*hot_peak + sw*feat
            result["multi_signal_blends"][name][str(sw)] = select(y, guard, incumbent, s, fold_ids)
    out = RESULTS / "pv_thermal_spatial_oof.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    top = {"baseline": baseline,
           "best_feature_points": sorted([(v["tp"], name, a, v["fold_tp"])
               for name, sweep in result["feature_residuals"].items() for a, v in sweep.items()], reverse=True)[:15],
           "best_multi_signal_points": sorted([(v["tp"], name, sw, v["fold_tp"])
               for name, sweep in result["multi_signal_blends"].items() for sw, v in sweep.items()], reverse=True)[:15],
           "saved": str(out)}
    print(json.dumps(top, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
