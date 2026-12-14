"""Group-held-out, fixed-quota OOF probe for robust local-thermal features."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
RESULTS = ROOT / "results"


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def features(X):
    # Channel 2 retains the pseudo-color-derived grayscale level. Ignore the
    # warped crop boundary, as the test-side physical probe does.
    g = np.asarray(X[:, 2, 4:-4, 4:-4], dtype=np.float32)
    flat = g.reshape(len(g), -1)
    q005, q01, q50, q90, q95, q99, q995 = np.quantile(flat, [0.005, 0.01, 0.5, 0.90, 0.95, 0.99, 0.995], axis=1)
    mean = flat.mean(axis=1)
    std = flat.std(axis=1) + 1e-5
    hot_mass = np.maximum(flat - q50[:, None], 0)
    cold_mass = np.maximum(q50[:, None] - flat, 0)
    return {
        "hot_peak": (q995 - q50) / std,
        "hot_q99": (q99 - q50) / std,
        "hot_upper_mean": (np.sort(flat, axis=1)[:, -max(1, flat.shape[1] // 100):].mean(axis=1) - q50) / std,
        "hot_area_2sigma": (flat > (q50[:, None] + 2 * std[:, None])).mean(axis=1),
        "hot_area_1sigma": (flat > (q50[:, None] + std[:, None])).mean(axis=1),
        "hot_cold_balance": (q995 - q50) / (q50 - q005 + 1e-5),
        "tail_skew": (q95 - q50) / (q50 - q05(flat) + 1e-5),
        "contrast": std,
        "hot_mass": hot_mass.mean(axis=1),
        "cold_mass": cold_mass.mean(axis=1),
        "brightness": mean,
        "asymmetry": mean - q50,
    }


def q05(flat):
    return np.quantile(flat, 0.05, axis=1)


def select(y, guard_rank, incumbent_rank, candidate_rank, alpha, fold_ids):
    k = max(1, round(len(y) * (900 / 16377)))
    core = min(k, round(k * (790 / 900)))
    pool = min(len(y), round(len(y) * (1400 / 16377)))
    base_order = np.argsort(-guard_rank, kind="stable")
    available = base_order[core:pool]
    score = (1 - alpha) * incumbent_rank + alpha * candidate_rank
    selected = np.r_[base_order[:core], available[np.argsort(-score[available], kind="stable")[:k - core]]]
    return {
        "tp": int(y[selected].sum()),
        "quota": int(k),
        "fold_tp": [int(y[selected[fold_ids[selected] == f]].sum()) for f in range(3)],
    }


def ap_auc(y, score):
    y = np.asarray(y, dtype=np.uint8)
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(-score, kind="stable")
    ranked = y[order]
    if ranked.sum() == 0 or ranked.sum() == len(ranked):
        return {"ap": None, "auc": None}
    precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    ap = float((precision * ranked).sum() / ranked.sum())
    order_asc = np.argsort(score, kind="stable")
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order_asc] = np.arange(len(score), dtype=np.float64)
    pos = y == 1
    auc = float((ranks[pos].sum() - pos.sum() * (pos.sum() - 1) / 2) / (pos.sum() * (~pos).sum()))
    return {"ap": ap, "auc": auc}


def main():
    cache = np.load(ROOT / "cache" / "pv_color_panel_views_v1.npz", allow_pickle=False)
    X, y, ids = cache["X_color"], cache["y"].astype(np.uint8), cache["ids"].astype(str)
    foldmap = json.loads((SOURCE / "work" / "folds.json").read_text(encoding="utf-8"))
    ranks = np.load(RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz", allow_pickle=False)
    rows, foldids = [], []
    names = None
    for f in ("0", "1", "2"):
        ix = np.flatnonzero(np.isin(ids, foldmap[f]))
        row = {k: v for k, v in features(X[ix]).items()}
        if names is None:
            names = list(row)
        rows.append(row)
        foldids.append(np.full(len(ix), int(f), dtype=np.uint8))
    y_all = np.concatenate([y[np.isin(ids, foldmap[f])] for f in ("0", "1", "2")])
    guard_rank = ranks["claude_rank"].astype(np.float64)
    incumbent_rank = ranks["incumbent_rank"].astype(np.float64)
    context_rank = ranks["context_rank"].astype(np.float64)
    if not np.array_equal(y_all, ranks["y"].astype(np.uint8)):
        raise RuntimeError("OOF cache and saved incumbent ranks do not align")
    fold_ids = np.concatenate(foldids)
    if len(y_all) != len(fold_ids):
        raise RuntimeError("fold id alignment failed")

    out = {
        "method": "cross-fold fixed-quota rerank using panel-internal thermal-tail statistics from pseudo-color OOF crops",
        "n": int(len(y_all)), "positives": int(y_all.sum()),
        "base_incumbent": select(y_all, guard_rank, incumbent_rank, incumbent_rank, 0, fold_ids),
        "features": {},
        "limitations": "three group-held-out folds; pooled global quota proxy, not a leaderboard score",
    }
    for name in names:
        raw = np.concatenate([r[name] for r in rows]).astype(np.float64)
        fr = np.concatenate([rank01(r[name]) for r in rows])
        out["features"][name] = {
            "correlation_with_incumbent": float(np.corrcoef(fr, incumbent_rank)[0, 1]),
            "alpha_sweep": {str(a): select(y_all, guard_rank, incumbent_rank, fr, a, fold_ids) for a in (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0)},
            "raw_quantiles": [float(v) for v in np.quantile(raw, [0.01, 0.5, 0.9, 0.99])],
        }
    # Pair combinations using OOF-only feature ranks to test whether hot and
    # cold contrast signals complement one another.
    rankmap = {name: np.concatenate([rank01(r[name]) for r in rows]) for name in names}
    combos = {
        "hot_peak_plus_area": 0.5 * rankmap["hot_peak"] + 0.5 * rankmap["hot_area_2sigma"],
        "hot_peak_minus_cold": 0.5 * rankmap["hot_peak"] + 0.5 * (1 - rankmap["cold_mass"]),
        "upper_tail_shape": (rankmap["hot_peak"] + rankmap["hot_area_2sigma"] + rankmap["hot_q99"]) / 3,
        "brightness_invariant": (rankmap["hot_peak"] + rankmap["hot_cold_balance"] + rankmap["hot_area_1sigma"]) / 3,
    }
    candidate_peak = 0.8 * incumbent_rank + 0.1 * context_rank + 0.1 * rankmap["hot_peak"]
    out["fold_ranking_metrics"] = {}
    for f in range(3):
        ix = fold_ids == f
        out["fold_ranking_metrics"][str(f)] = {
            "n": int(ix.sum()), "positives": int(y_all[ix].sum()),
            "incumbent": ap_auc(y_all[ix], incumbent_rank[ix]),
            "context_thermal_c010_t010": ap_auc(y_all[ix], candidate_peak[ix]),
        }
    out["combinations"] = {n: {str(a): select(y_all, guard_rank, incumbent_rank, s, a, fold_ids) for a in (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5)} for n, s in combos.items()}
    out["context_thermal_grid"] = {}
    for fname in ("hot_peak", "hot_q99", "hot_area_1sigma"):
        fr = rankmap[fname]
        grid = {}
        for cw in (0.0, 0.05, 0.1, 0.2, 0.3):
            for tw in (0.0, 0.05, 0.1, 0.2, 0.3):
                if cw + tw > 0.5:
                    continue
                candidate = (1 - cw - tw) * incumbent_rank + cw * context_rank + tw * fr
                grid[f"context={cw:.2f},thermal={tw:.2f}"] = select(y_all, guard_rank, incumbent_rank, candidate, 1.0, fold_ids)
        out["context_thermal_grid"][fname] = grid
    path = RESULTS / "pv_thermal_shape_oof.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    single = []
    for name, values in out["features"].items():
        for alpha, row in values["alpha_sweep"].items():
            single.append((row["tp"], name, alpha, row["fold_tp"]))
    print(json.dumps({
        "baseline": out["base_incumbent"],
        "best_single_feature_points": sorted(single, reverse=True)[:12],
        "best_context_thermal_points": {
            name: sorted([(v["tp"], k, v["fold_tp"]) for k, v in grid.items()], reverse=True)[:12]
            for name, grid in out["context_thermal_grid"].items()
        },
        "full_result": str(path),
    }, ensure_ascii=False, indent=2))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
