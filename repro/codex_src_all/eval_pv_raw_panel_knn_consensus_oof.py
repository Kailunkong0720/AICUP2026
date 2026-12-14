"""Evaluate conservative same-sequence raw-crop rank consensus on existing OOF rows.

For a query panel, take up to three nearest crops from different frames in its
held-out source group. Only use a consensus when at least two neighbors have
raw-thermal cosine >= 0.95. This is a fixed, transductive consistency rule;
it does not read neighbor labels or fit on the held-out group.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
RESULTS = ROOT / "results"
CACHE = ROOT / "cache" / "pv_color_panel_views_v1.npz"
OOF_BASE = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
OOF_META = RESULTS / "pv_size_conditional_rank_oof_features.npz"
OOF_PAIR = RESULTS / "pv_pairwise_seed_consensus_oof_scores.npz"
OOF_RAW = RESULTS / "pv_raw_panel_retrieval_oof_scores.npz"
OUT_JSON = RESULTS / "pv_raw_panel_knn_consensus_oof.json"
OUT_NPZ = RESULTS / "pv_raw_panel_knn_consensus_oof_scores.npz"

SIM_THRESHOLD = 0.95
TOP_K = 3
MIN_NEIGHBORS = 2
CONSENSUS_SHARE = 0.50


def rank01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return np.full(len(values), 0.5)
    return (rankdata(values, method="average") - 1) / (len(values) - 1)


def summarize_selection(y: np.ndarray, folds: np.ndarray,
                        selected: np.ndarray) -> dict:
    return {
        "tp": int(y[selected].sum()),
        "quota": int(len(selected)),
        "fold_tp": [int(y[selected[folds[selected] == f]].sum())
                    for f in sorted(np.unique(folds).tolist())],
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for raw crop matching")
    torch.set_num_threads(8)

    cache = np.load(CACHE, allow_pickle=False)
    ids_all = cache["ids"].astype(str)
    # Channel 2 is the uncolored thermal view. The stored crops are float16.
    crops = cache["X_color"][:, 2].astype(np.float32).reshape(len(ids_all), -1)
    crops -= crops.mean(axis=1, keepdims=True)
    crops /= np.linalg.norm(crops, axis=1, keepdims=True).clip(1e-8)

    base = np.load(OOF_BASE, allow_pickle=False)
    meta = np.load(OOF_META, allow_pickle=False)
    pair = np.load(OOF_PAIR, allow_pickle=False)
    raw = np.load(OOF_RAW, allow_pickle=False)
    ids = meta["ids"].astype(str)
    y = pair["y"].astype(np.uint8)
    folds = pair["fold_ids"].astype(np.uint8)
    own_rank = pair["mean_seed_rank"].astype(np.float64)
    if not (np.array_equal(base["y"], y)
            and np.array_equal(meta["y"], y)
            and np.array_equal(raw["y"], y)
            and np.array_equal(raw["fold_ids"], folds)):
        raise RuntimeError("OOF artifact labels/folds are not aligned")

    # Match repeated frame IDs by occurrence so polygon rows remain in order.
    row_lookup: dict[tuple[str, int], int] = {}
    seen: defaultdict[str, int] = defaultdict(int)
    for row, frame_id in enumerate(ids_all):
        row_lookup[(frame_id, seen[frame_id])] = row
        seen[frame_id] += 1
    occurrence: defaultdict[str, int] = defaultdict(int)
    crop_rows = []
    for frame_id in ids:
        crop_rows.append(row_lookup[(frame_id, occurrence[frame_id])])
        occurrence[frame_id] += 1
    crop_rows = np.asarray(crop_rows, dtype=np.int64)
    if not np.array_equal(cache["y"][crop_rows], y):
        raise RuntimeError("crop cache and OOF labels are not aligned")

    with (SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv").open(
            "r", encoding="utf-8-sig", newline="") as f:
        group_map = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    groups = np.asarray([group_map[i] for i in ids])

    # Return top-K similarities and query-relative OOF indices. As with the
    # previous retrieval experiment, only rows with saved out-of-fold scores
    # may contribute ranks, and same-frame matches are prohibited.
    top_sim = np.full((len(ids), TOP_K), -np.inf, dtype=np.float32)
    top_oof = np.full((len(ids), TOP_K), -1, dtype=np.int64)
    for group in sorted(np.unique(groups)):
        q = np.flatnonzero(groups == group)
        bank = q
        bank_t = torch.from_numpy(np.ascontiguousarray(crops[crop_rows[bank]])).cuda()
        query_frames = ids[q]
        bank_frames = ids[bank]
        for start in range(0, len(q), 256):
            qi = q[start:start + 256]
            q_t = torch.from_numpy(np.ascontiguousarray(crops[crop_rows[qi]])).cuda()
            sim = q_t @ bank_t.T
            same_frame = query_frames[start:start + len(qi), None] == bank_frames[None, :]
            sim.masked_fill_(torch.from_numpy(same_frame).cuda(), -torch.inf)
            values, indices = sim.topk(TOP_K, dim=1)
            top_sim[qi] = values.cpu().numpy()
            top_oof[qi] = q[indices.cpu().numpy()]

    valid_neighbor = top_sim >= SIM_THRESHOLD
    neighbor_count = valid_neighbor.sum(axis=1)
    neighbor_ranks = own_rank[top_oof.clip(min=0)]
    mean_neighbor_rank = np.divide(
        np.where(valid_neighbor, neighbor_ranks, 0.0).sum(axis=1),
        neighbor_count,
        out=np.zeros(len(y), dtype=np.float64),
        where=neighbor_count > 0,
    )
    use_consensus = neighbor_count >= MIN_NEIGHBORS
    consensus_rank = own_rank.copy()
    consensus_rank[use_consensus] = (
        (1 - CONSENSUS_SHARE) * own_rank[use_consensus]
        + CONSENSUS_SHARE * mean_neighbor_rank[use_consensus]
    )

    from eval_pv_pairwise_seed_consensus_oof import policy_selection

    guard = base["claude_rank"].astype(np.float64)
    incumbent = base["incumbent_rank"].astype(np.float64)
    base_selected, policy = policy_selection(y, guard, incumbent, own_rank)
    old_max = raw["intra_max_pair_rank"].astype(np.float64)
    old_max_selected, _ = policy_selection(y, guard, incumbent, old_max)
    candidate_selected, _ = policy_selection(y, guard, incumbent, consensus_rank)

    folds_out = []
    for fold in sorted(np.unique(folds)):
        mask = folds == fold
        folds_out.append({
            "fold": int(fold),
            "rows": int(mask.sum()),
            "positives": int(y[mask].sum()),
            "baseline_ap": float(average_precision_score(y[mask], own_rank[mask])),
            "consensus_ap": float(average_precision_score(y[mask], consensus_rank[mask])),
            "baseline_quota_tp": int(y[np.intersect1d(base_selected, np.flatnonzero(mask))].sum()),
            "maxpool_quota_tp": int(y[np.intersect1d(old_max_selected, np.flatnonzero(mask))].sum()),
            "consensus_quota_tp": int(y[np.intersect1d(candidate_selected, np.flatnonzero(mask))].sum()),
        })

    result = {
        "method": "within-group top-3 raw thermal crop rank consensus; exclude same frame; require at least two different-frame neighbors with cosine >= 0.95; replace own pairwise rank by 50/50 own and mean neighbor rank",
        "similarity_threshold": SIM_THRESHOLD,
        "top_k": TOP_K,
        "minimum_neighbors": MIN_NEIGHBORS,
        "consensus_share": CONSENSUS_SHARE,
        "policy": policy,
        "baseline": summarize_selection(y, folds, base_selected),
        "previous_maxpool": summarize_selection(y, folds, old_max_selected),
        "candidate": summarize_selection(y, folds, candidate_selected),
        "rows_using_consensus": int(use_consensus.sum()),
        "fraction_using_consensus": float(use_consensus.mean()),
        "mean_qualifying_neighbors": float(neighbor_count[use_consensus].mean()) if use_consensus.any() else 0.0,
        "by_fold": folds_out,
        "limitations": "The saved model OOF covers only three positive-bearing folds and 23,878/26,701 rows; this global quota proxy omits four source groups, including negative-only data. Results are screening evidence and cannot establish leaderboard improvement.",
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(OUT_NPZ, y=y, folds=folds, groups=groups,
                        top_similarity=top_sim, top_neighbor_oof=top_oof,
                        neighbor_count=neighbor_count, own_rank=own_rank,
                        consensus_rank=consensus_rank)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
