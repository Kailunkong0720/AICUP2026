"""Probe per-image rank calibration under the existing fixed-quota OOF policy."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
CACHE = ROOT / "cache" / "pv_color_panel_views_v1.npz"
BASE_RANKS = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
PEER_RANKS = RESULTS / "pv_thermal_peer_oof_ranks.npz"
RATE = 900 / 16377
CORE_SHARE = 790 / 900
POOL_SHARE = 1400 / 16377


def rank01(values):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return np.full(len(values), 0.5, dtype=np.float64)
    return (rankdata(values, method="average") - 1.0) / (len(values) - 1.0)


def imagewise_rank(values, image_ids):
    out = np.empty(len(values), dtype=np.float64)
    for image in np.unique(image_ids):
        m = image_ids == image
        out[m] = rank01(values[m])
    return out


def shrink_imagewise(global_rank, local_rank, image_ids, prior_count):
    """Shrink unstable small-image percentiles toward the fold-global percentile."""
    out = np.empty(len(global_rank), dtype=np.float64)
    for image in np.unique(image_ids):
        m = image_ids == image
        n = int(m.sum())
        local_weight = n / (n + prior_count) if prior_count > 0 else 1.0
        out[m] = (1.0 - local_weight) * global_rank[m] + local_weight * local_rank[m]
    return out


def select(y, guard, score, fold_ids):
    quota = max(1, round(len(y) * RATE))
    core = min(quota, round(quota * CORE_SHARE))
    pool = max(core, min(len(y), round(len(y) * POOL_SHARE)))
    guard_order = np.argsort(-guard, kind="stable")
    available = guard_order[core:pool]
    selected = np.r_[guard_order[:core], available[np.argsort(-score[available], kind="stable")[:quota-core]]]
    return {
        "tp": int(y[selected].sum()),
        "quota": int(quota),
        "fold_tp": [int(y[selected[fold_ids[selected] == f]].sum()) for f in range(3)],
        "selected_from_pool_tp": int(y[selected[fold_ids[selected] >= 0]].sum() - y[guard_order[:core]].sum()),
    }


def main():
    cache = np.load(CACHE, allow_pickle=False)
    all_ids = cache["ids"].astype(str)
    all_y = cache["y"].astype(np.uint8)
    folds = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    ids_parts, y_parts, fold_parts = [], [], []
    for fi, fold in enumerate(("0", "1", "2")):
        m = np.isin(all_ids, folds[fold])
        ids_parts.append(all_ids[m])
        y_parts.append(all_y[m])
        fold_parts.append(np.full(int(m.sum()), fi, dtype=np.uint8))
    image_ids = np.concatenate(ids_parts)
    labels = np.concatenate(y_parts)
    fold_ids = np.concatenate(fold_parts)

    base = np.load(BASE_RANKS, allow_pickle=False)
    peers = np.load(PEER_RANKS, allow_pickle=False)
    if not np.array_equal(labels, base["y"].astype(np.uint8)):
        raise RuntimeError("OOF image order does not match saved score ranks")
    if len(image_ids) != len(peers["neighbor_residual"]):
        raise RuntimeError("OOF peer feature length mismatch")

    incumbent = base["incumbent_rank"].astype(np.float64)
    context = base["context_rank"].astype(np.float64)
    guard = base["claude_rank"].astype(np.float64)
    peer = peers["neighbor_residual"].astype(np.float64)
    peak = peers["hot_peak"].astype(np.float64)
    baseline = select(labels, guard, incumbent, fold_ids)

    local_inc = imagewise_rank(incumbent, image_ids)
    local_ctx = imagewise_rank(context, image_ids)
    local_peer = imagewise_rank(peer, image_ids)
    local_peak = imagewise_rank(peak, image_ids)

    candidates = {"baseline_global_incumbent": incumbent}
    for prior in (20, 50, 100, 200):
        local_inc_shrunk = shrink_imagewise(incumbent, local_inc, image_ids, prior)
        local_ctx_shrunk = shrink_imagewise(context, local_ctx, image_ids, prior)
        local_peer_shrunk = shrink_imagewise(peer, local_peer, image_ids, prior)
        local_peak_shrunk = shrink_imagewise(peak, local_peak, image_ids, prior)
        for w in (0.10, 0.25, 0.50, 1.00):
            candidates[f"inc_local_prior{prior}_w{w:.2f}"] = (1-w)*incumbent + w*local_inc_shrunk
        for w in (0.05, 0.10, 0.20):
            candidates[f"inc85_localctx_prior{prior}_w{w:.2f}"] = 0.85*incumbent + 0.15*((1-w)*context + w*local_ctx_shrunk)
            candidates[f"inc90_localpeer_prior{prior}_w{w:.2f}"] = 0.90*incumbent + 0.10*((1-w)*peer + w*local_peer_shrunk)
            candidates[f"inc90_localpeak_prior{prior}_w{w:.2f}"] = 0.90*incumbent + 0.10*((1-w)*peak + w*local_peak_shrunk)
        for local_inc_w in (0.0, 0.25, 0.50):
            inc = (1-local_inc_w)*incumbent + local_inc_w*local_inc_shrunk
            for local_ctx_w in (0.0, 0.50, 1.0):
                ctx = (1-local_ctx_w)*context + local_ctx_w*local_ctx_shrunk
                for local_peer_w in (0.0, 0.50, 1.0):
                    p = (1-local_peer_w)*peer + local_peer_w*local_peer_shrunk
                    name = f"triple_i{local_inc_w:.2f}_c{local_ctx_w:.2f}_p{local_peer_w:.2f}_prior{prior}"
                    candidates[name] = 0.85*inc + 0.10*ctx + 0.05*p

    rows = {name: select(labels, guard, score, fold_ids) for name, score in candidates.items()}
    ranked = sorted(rows.items(), key=lambda item: (item[1]["tp"], min(item[1]["fold_tp"])), reverse=True)
    result = {
        "method": "within-image percentile calibration of existing group-held-out ranks with empirical-Bayes shrinkage to fold-global ranks",
        "n": int(len(labels)), "positives": int(labels.sum()),
        "image_count": int(len(np.unique(image_ids))),
        "image_panel_count_quantiles": [float(x) for x in np.quantile(np.unique(image_ids, return_counts=True)[1], [0, .25, .5, .75, 1])],
        "baseline": baseline,
        "top_candidates": [{"name": name, **scores} for name, scores in ranked[:20]],
        "all_candidates": rows,
        "validation": "group-held-out folds, protected-790 share, 1,400/16,377 pool share, fixed global quota",
        "limitations": "OOF groups are few and prior tuning exists; within-image ranks can fail when image samples are small or heterogeneous; proxy is not leaderboard evidence",
    }
    out = RESULTS / "pv_imagewise_rank_calibration_oof.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS / "pv_imagewise_rank_calibration_oof_scores.npz",
                        y=labels, ids=image_ids, fold_ids=fold_ids,
                        incumbent=incumbent, context=context, neighbor_residual=peer,
                        local_incumbent=local_inc, local_context=local_ctx,
                        local_neighbor_residual=local_peer)
    print(json.dumps({"baseline": baseline, "top_candidates": result["top_candidates"], "saved": str(out)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
