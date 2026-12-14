"""Screen a low-capacity, group-balanced thermal hot-position prior.

The prior is estimated from label-free hot-tail locations on the *training*
panel crops only. Every OOF fold is scored using a prior fit without any
examples from its acquisition groups. It is an error-analysis experiment; it
does not alter source labels or submission files.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
CACHE = ROOT / "cache" / "pv_color_panel_views_v1.npz"
BASE = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
TTA = RESULTS / "pv_pairwise_rotation_tta_oof_scores.npz"
OUT = RESULTS / "pv_hotspot_position_prior_oof.json"
OUT_NPZ = RESULTS / "pv_hotspot_position_prior_oof_scores.npz"

FOLDS = ("0", "1", "2")
GRID = 4
ALPHA = 0.257
KEEP_SWAPS = 17
PROTECT_SHARE = 790 / 900
POOL_SHARE = 1400 / 16377
RATE = 900 / 16377
POSITION_BLEND = 0.05
PRIOR_MASS = 0.02


def rank01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return np.full(len(x), 0.5)
    return (rankdata(x, method="average") - 1) / (len(x) - 1)


def hot_tail_map(x: np.ndarray) -> np.ndarray:
    """Normalize q95-excess mass into a fixed 4x4 panel-relative map."""
    n, h, w = x.shape
    x = x[:, 4:-4, 4:-4].astype(np.float32, copy=False)
    q = np.quantile(x, 0.95, axis=(1, 2), keepdims=True)
    tail = np.maximum(x - q, 0.0)
    # Reduce to a fixed grid while preserving the short/long panel axes.
    hh, ww = tail.shape[1:]
    y_edges = np.linspace(0, hh, GRID + 1, dtype=int)
    x_edges = np.linspace(0, ww, GRID + 1, dtype=int)
    maps = np.empty((n, GRID * GRID), dtype=np.float32)
    for gy in range(GRID):
        for gx in range(GRID):
            cell = tail[:, y_edges[gy]:y_edges[gy+1], x_edges[gx]:x_edges[gx+1]]
            maps[:, gy * GRID + gx] = cell.sum(axis=(1, 2))
    maps /= maps.sum(axis=1, keepdims=True) + 1e-8
    return maps


def fit_position_loglr(maps: np.ndarray, y: np.ndarray, groups: np.ndarray,
                       train: np.ndarray) -> np.ndarray:
    """Equal-weight source-group positive/negative thermal-position log LR."""
    p_by_group, n_by_group = [], []
    for group in np.unique(groups[train]):
        idx = train & (groups == group)
        pos, neg = idx & (y == 1), idx & (y == 0)
        if pos.any():
            p_by_group.append(maps[pos].mean(axis=0))
        if neg.any():
            n_by_group.append(maps[neg].mean(axis=0))
    if len(p_by_group) < 2 or len(n_by_group) < 2:
        raise RuntimeError("not enough source groups/classes to estimate position prior")
    pos_map = np.mean(p_by_group, axis=0)
    neg_map = np.mean(n_by_group, axis=0)
    # Add a fixed uniform prior to suppress rare-cell spikes.
    pos_map = pos_map + PRIOR_MASS / len(pos_map)
    neg_map = neg_map + PRIOR_MASS / len(neg_map)
    pos_map /= pos_map.sum()
    neg_map /= neg_map.sum()
    return np.log(pos_map / neg_map)


def select(y: np.ndarray, guard: np.ndarray, score: np.ndarray) -> np.ndarray:
    n = len(y)
    quota = max(1, round(n * RATE))
    core = min(quota, round(quota * PROTECT_SHARE))
    pool = max(core, min(n, round(n * POOL_SHARE)))
    order = np.argsort(-guard, kind="stable")
    protected = order[:core]
    available = order[core:pool]
    return np.r_[protected, available[np.argsort(-score[available], kind="stable")[:quota-core]]]


def partial_swap(y: np.ndarray, guard: np.ndarray, incumbent: np.ndarray,
                 pair_rank: np.ndarray, position_rank: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    score = (1 - ALPHA) * incumbent + ALPHA * pair_rank
    if position_rank is not None:
        score = (1 - POSITION_BLEND) * score + POSITION_BLEND * position_rank
    base = select(y, guard, incumbent)
    full = select(y, guard, score)
    adds, removes = np.setdiff1d(full, base), np.setdiff1d(base, full)
    adds = adds[np.argsort(-score[adds], kind="stable")]
    removes = removes[np.argsort(score[removes], kind="stable")]
    chosen = np.r_[np.setdiff1d(base, removes[:KEEP_SWAPS]), adds[:KEEP_SWAPS]]
    return chosen, score


def metrics(y: np.ndarray, folds: np.ndarray, selected: np.ndarray) -> dict:
    return {
        "tp": int(y[selected].sum()),
        "quota": int(len(selected)),
        "fold_tp": [int(y[selected[folds[selected] == f]].sum()) for f in range(3)],
    }


def main() -> None:
    cache = np.load(CACHE, allow_pickle=False)
    X, y_all, ids_all = cache["X_color"], cache["y"].astype(np.uint8), cache["ids"].astype(str)
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    with (SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv").open(
            "r", encoding="utf-8-sig", newline="") as f:
        group_by_id = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}

    rows = np.concatenate([np.flatnonzero(np.isin(ids_all, foldmap[f])) for f in FOLDS])
    y = y_all[rows]
    ids = ids_all[rows]
    folds = np.concatenate([np.full(np.isin(ids_all, foldmap[f]).sum(), i, dtype=np.uint8)
                            for i, f in enumerate(FOLDS)])
    groups = np.asarray([group_by_id[i] for i in ids])
    maps = hot_tail_map(X[rows, 1])

    base = np.load(BASE, allow_pickle=False)
    tta = np.load(TTA, allow_pickle=False)
    for name, arr, expected in (("labels", base["y"], y), ("TTA labels", tta["y"], y),
                                ("TTA fold IDs", tta["fold_ids"], folds)):
        if not np.array_equal(arr.astype(expected.dtype), expected):
            raise RuntimeError(f"OOF {name} order differs from the thermal cache")

    guard = base["claude_rank"].astype(np.float64)
    incumbent = base["incumbent_rank"].astype(np.float64)
    pair_rank = rankdata(tta["mean_probabilities_identity"], method="average")
    pair_rank = np.empty(len(y), dtype=np.float64)
    for fold in range(3):
        m = folds == fold
        pair_rank[m] = rank01(tta["mean_probabilities_identity"][m])

    pos_score = np.zeros(len(y), dtype=np.float64)
    fold_summaries = []
    for fold in range(3):
        train, valid = folds != fold, folds == fold
        loglr = fit_position_loglr(maps, y, groups, train)
        pos_score[valid] = maps[valid] @ loglr
        feature_rank = rank01(pos_score[valid])
        local_y = y[valid]
        baseline_selected, _ = partial_swap(y[valid], guard[valid], incumbent[valid], pair_rank[valid])
        selected, _ = partial_swap(y[valid], guard[valid], incumbent[valid],
                                   pair_rank[valid], feature_rank)
        fold_summaries.append({
            "fold": fold,
            "held_out_groups": sorted(np.unique(groups[valid]).tolist()),
            "panels": int(valid.sum()),
            "positives": int(y[valid].sum()),
            "position_prior_loglr": np.round(loglr.reshape(GRID, GRID), 4).tolist(),
            "positive_training_groups": int(sum(np.any(train & (groups == g) & (y == 1))
                                                 for g in np.unique(groups))),
            "selected_baseline_tp": int(y[valid][baseline_selected].sum()),
            "selected_candidate_tp": int(y[valid][selected].sum()),
            "delta_tp": int(y[valid][selected].sum() - y[valid][baseline_selected].sum()),
            "ap_position_only": float((np.cumsum(y[valid][np.argsort(-pos_score[valid])]) /
                                        np.arange(1, valid.sum()+1) *
                                        y[valid][np.argsort(-pos_score[valid])]).sum() /
                                       max(int(y[valid].sum()), 1)),
        })

    # Apply the cross-fitted prior and report a pooled quota under the exact
    # incumbent policy. This is a screening metric; no test labels are used.
    baseline_selected, _ = partial_swap(y, guard, incumbent, pair_rank)
    position_rank = np.empty_like(pos_score)
    for fold in range(3):
        m = folds == fold
        position_rank[m] = rank01(pos_score[m])
    candidate_selected, candidate_combined = partial_swap(y, guard, incumbent,
                                                           pair_rank, position_rank)

    output = {
        "method": "4x4 group-balanced log-likelihood prior over within-panel q95 thermal-tail mass; cross-fitted by acquisition fold",
        "n": int(len(y)),
        "positives": int(y.sum()),
        "source_groups": sorted(np.unique(groups).tolist()),
        "features": {"channel": "local-relative thermal contrast", "tail": "above per-panel q95", "grid": "4x4 fixed", "group_balancing": "equal weight per source group and class"},
        "candidate_policy": {"pairwise_rank_blend": ALPHA, "position_rank_blend": POSITION_BLEND, "protected_core_rate": PROTECT_SHARE, "pool_rate": POOL_SHARE, "partial_swaps": KEEP_SWAPS},
        "baseline": metrics(y, folds, baseline_selected),
        "candidate": metrics(y, folds, candidate_selected),
        "fold_diagnostics": fold_summaries,
        "limitations": "OOF screening only; folds have unequal group composition and past candidate selection makes the pooled quota proxy optimistic",
    }
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(OUT_NPZ, y=y, fold_ids=folds, groups=groups, hot_tail_maps=maps,
                        position_loglr_oof=pos_score, position_rank_oof=position_rank,
                        candidate_rank_oof=candidate_combined)
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
