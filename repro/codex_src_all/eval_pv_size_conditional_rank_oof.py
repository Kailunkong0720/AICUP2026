"""Evaluate panel-size-conditioned ranking on group-held-out OOF panels."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import rankdata


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
LABELS = SOURCE / "9_16_train_set" / "train" / "IR" / "label"
RESULTS = ROOT / "results"
BASE_RANKS = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
PEER_RANKS = RESULTS / "pv_thermal_peer_oof_ranks.npz"
RATE = 900 / 16377
CORE_SHARE = 790 / 900
POOL_SHARE = 1400 / 16377


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return np.full(len(x), 0.5)
    return (rankdata(x, method="average") - 1) / (len(x) - 1)


def stratified_rank(x, strata, fold_ids):
    out = np.empty(len(x), dtype=np.float64)
    for f in range(3):
        fm = fold_ids == f
        for group in np.unique(strata[fm]):
            m = fm & (strata == group)
            if m.sum() < 25:
                out[m] = rank01(x[fm])[np.flatnonzero(m[fm])]
            else:
                out[m] = rank01(x[m])
    return out


def average_precision(y, score):
    y = np.asarray(y, dtype=np.uint8)
    if y.sum() == 0:
        return None
    order = np.argsort(-score, kind="stable")
    yy = y[order]
    precision = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    return float((precision * yy).sum() / yy.sum())


def select(y, guard, score, fold_ids):
    quota = max(1, round(len(y) * RATE))
    core = min(quota, round(quota * CORE_SHARE))
    pool = max(core, min(len(y), round(len(y) * POOL_SHARE)))
    order = np.argsort(-guard, kind="stable")
    avail = order[core:pool]
    selected = np.r_[order[:core], avail[np.argsort(-score[avail], kind="stable")[:quota-core]]]
    return {"tp": int(y[selected].sum()), "quota": quota,
            "fold_tp": [int(y[selected[fold_ids[selected] == f]].sum()) for f in range(3)],
            "fold_ap": [average_precision(y[fold_ids == f], score[fold_ids == f]) for f in range(3)]}


def main():
    cache = np.load(ROOT / "cache" / "pv_color_panel_views_v1.npz", allow_pickle=False)
    all_ids = cache["ids"].astype(str)
    all_y = cache["y"].astype(np.uint8)
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))

    # Reconstruct polygon short-side lengths in the same sorted annotation order as the cache.
    sizes = []
    polygon_ids = []
    for path in sorted(LABELS.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        shapes = [s for s in d["shapes"] if len(s.get("points", [])) >= 3]
        for shape in shapes:
            rect = cv2.minAreaRect(np.asarray(shape["points"], dtype=np.float32))
            sizes.append(max(1.0, float(min(rect[1]))))
            polygon_ids.append(path.stem)
    sizes = np.asarray(sizes, dtype=np.float64)
    if not np.array_equal(all_ids, np.asarray(polygon_ids, dtype=str)):
        raise RuntimeError("polygon sizes do not align with cached panel rows")

    ids_parts, y_parts, size_parts, fold_parts = [], [], [], []
    for fi, fold in enumerate(("0", "1", "2")):
        m = np.isin(all_ids, foldmap[fold])
        ids_parts.append(all_ids[m]); y_parts.append(all_y[m]); size_parts.append(sizes[m])
        fold_parts.append(np.full(int(m.sum()), fi, dtype=np.uint8))
    ids = np.concatenate(ids_parts)
    y = np.concatenate(y_parts)
    short_side = np.concatenate(size_parts)
    fold_ids = np.concatenate(fold_parts)

    base = np.load(BASE_RANKS, allow_pickle=False)
    peer_data = np.load(PEER_RANKS, allow_pickle=False)
    if not np.array_equal(y, base["y"].astype(np.uint8)):
        raise RuntimeError("OOF score order does not match labels")
    inc = base["incumbent_rank"].astype(np.float64)
    ctx = base["context_rank"].astype(np.float64)
    guard = base["claude_rank"].astype(np.float64)
    peer = peer_data["neighbor_residual"].astype(np.float64)
    baseline_mix = 0.85*inc + 0.10*ctx + 0.05*peer
    baseline = select(y, guard, inc, fold_ids)

    strata_defs = {
        "fixed_30_60_100": np.digitize(short_side, [30, 60, 100]),
    }
    for quantiles in (3, 4, 6, 8):
        strata = np.empty(len(y), dtype=np.int16)
        for f in range(3):
            m = fold_ids == f
            edges = np.unique(np.quantile(short_side[m], np.linspace(0, 1, quantiles+1)[1:-1]))
            strata[m] = np.digitize(short_side[m], edges)
        strata_defs[f"within_fold_q{quantiles}"] = strata

    candidates = {"incumbent_global": inc, "inc85_ctx10_peer05_global": baseline_mix}
    summaries = {}
    for strata_name, strata in strata_defs.items():
        inc_s = stratified_rank(inc, strata, fold_ids)
        ctx_s = stratified_rank(ctx, strata, fold_ids)
        peer_s = stratified_rank(peer, strata, fold_ids)
        for alpha in (0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0):
            candidates[f"inc_size_{strata_name}_a{alpha:.2f}"] = (1-alpha)*inc + alpha*inc_s
            candidates[f"mix_size_{strata_name}_a{alpha:.2f}"] = (1-alpha)*baseline_mix + alpha*(0.85*inc_s + 0.10*ctx_s + 0.05*peer_s)
        candidates[f"mix_local_inc_{strata_name}"] = 0.85*inc_s + 0.10*ctx + 0.05*peer
        candidates[f"mix_local_ctx_{strata_name}"] = 0.85*inc + 0.10*ctx_s + 0.05*peer
        candidates[f"mix_local_peer_{strata_name}"] = 0.85*inc + 0.10*ctx + 0.05*peer_s
        counts = {str(int(b)): {"n": int(((fold_ids == f) & (strata == b)).sum()),
                                "positives": int(y[(fold_ids == f) & (strata == b)].sum())}
                  for f in range(3) for b in np.unique(strata[fold_ids == f])}
        summaries[strata_name] = {"strata_counts_by_fold": counts}

    rows = {name: select(y, guard, score, fold_ids) for name, score in candidates.items()}
    ranked = sorted(rows.items(), key=lambda kv: (kv[1]["tp"], min(kv[1]["fold_tp"])), reverse=True)
    outdata = {
        "method": "rank normalization within panel short-side size strata, preserving the incumbent protected-core and fixed-global-quota policy",
        "n": int(len(y)), "positives": int(y.sum()),
        "short_side_quantiles_by_fold": {str(f): [float(v) for v in np.quantile(short_side[fold_ids == f], [0, .1, .25, .5, .75, .9, 1])] for f in range(3)},
        "baseline": baseline, "strata": summaries,
        "top_candidates": [{"name": n, **r} for n, r in ranked[:25]],
        "all_candidates": rows,
        "validation": "group-held-out OOF, protected-790 share, 1,400/16,377 pool share, fixed global quota",
        "limitations": "panel size is correlated with acquisition domain; only three positive-containing held-out folds; proxy results may reflect one-scene adaptation and are not leaderboard evidence",
    }
    out = RESULTS / "pv_size_conditional_rank_oof.json"
    out.write_text(json.dumps(outdata, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS / "pv_size_conditional_rank_oof_features.npz",
                        y=y, ids=ids, fold_ids=fold_ids, short_side=short_side,
                        incumbent=inc, context=ctx, peer=peer)
    print(json.dumps({"baseline": baseline, "top_candidates": outdata["top_candidates"], "saved": str(out)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
