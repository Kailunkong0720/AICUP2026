"""Evaluate strict cross-group thermal-crop retrieval and inspect test overlap.

Training rows are matched against all *other* source groups, so the query
group's labels cannot enter its gallery. A fixed cosine threshold (0.95) gates
one-neighbor label transfer, blended at 5% into the existing four-seed rank.
The test section reports similarity diagnostics only; it does not alter files.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
BASE = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
META = RESULTS / "pv_size_conditional_rank_oof_features.npz"
PAIR = RESULTS / "pv_pairwise_seed_consensus_oof_scores.npz"
RAW_IN = WORK / "preds_test_tta.json"
OUT = RESULTS / "pv_raw_panel_retrieval_oof_and_test.json"
OUT_NPZ = RESULTS / "pv_raw_panel_retrieval_oof_scores.npz"

SIM_THRESHOLD = 0.95
RETRIEVAL_BLEND = 0.05
BLOCK = 256
TEST_BATCH = 256

sys.path.insert(0, str(WORK))
import hotspot_cls as H  # noqa: E402
from eval_pv_pairwise_seed_consensus_oof import policy_selection, summarize  # noqa: E402
from eval_pv_group_crossfit_stack_oof import rank01  # noqa: E402


def fingerprints(crops: np.ndarray) -> np.ndarray:
    """Centered, L2-normalized full-resolution raw-thermal crop fingerprints."""
    x = np.asarray(crops, dtype=np.float32).reshape(len(crops), -1).copy()
    x -= x.mean(axis=1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)
    return x


def cuda_top1(query: np.ndarray, bank: np.ndarray,
              query_ids: np.ndarray | None = None,
              bank_ids: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for pairwise crop matching")
    device = "cuda"
    bank_t = torch.from_numpy(np.ascontiguousarray(bank)).to(device)
    best_sim = np.full(len(query), -np.inf, np.float32)
    best_idx = np.full(len(query), -1, np.int64)
    with torch.inference_mode():
        for start in range(0, len(query), BLOCK):
            q_t = torch.from_numpy(np.ascontiguousarray(query[start:start + BLOCK])).to(device)
            sim = q_t @ bank_t.T
            if query_ids is not None and bank_ids is not None:
                same_frame = query_ids[start:start + BLOCK, None] == bank_ids[None, :]
                sim.masked_fill_(torch.from_numpy(same_frame).to(device), -torch.inf)
            values, indices = sim.max(dim=1)
            best_sim[start:start + len(values)] = values.cpu().numpy()
            best_idx[start:start + len(values)] = indices.cpu().numpy()
    return best_sim, best_idx


def summarize_similarity(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "p10": float(np.quantile(values, 0.10)),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "p99": float(np.quantile(values, 0.99)),
        "share_at_least_095": float(np.mean(values >= SIM_THRESHOLD)),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(8)
    H.set_crop(64, 96)
    H.set_margin(0)
    X, y_all, ids_all = H.load_dataset()
    y_all = y_all.astype(np.uint8)
    ids_all = ids_all.astype(str)
    train_features = fingerprints(X[:, 2])
    del X

    base = np.load(BASE, allow_pickle=False)
    meta = np.load(META, allow_pickle=False)
    pair = np.load(PAIR, allow_pickle=False)
    ids = meta["ids"].astype(str)
    y = base["y"].astype(np.uint8)
    folds = meta["fold_ids"].astype(np.uint8)
    pair_rank = pair["mean_seed_rank"].astype(np.float64)
    if not (np.array_equal(meta["y"].astype(np.uint8), y)
            and np.array_equal(pair["y"].astype(np.uint8), y)
            and np.array_equal(pair["fold_ids"].astype(np.uint8), folds)):
        raise RuntimeError("OOF labels/folds are not aligned")

    row_lookup: dict[tuple[str, int], int] = {}
    seen = defaultdict(int)
    for row, image_id in enumerate(ids_all):
        occurrence = seen[image_id]
        row_lookup[(image_id, occurrence)] = row
        seen[image_id] += 1
    oof_occurrence = defaultdict(int)
    oof_rows = []
    for image_id in ids:
        occurrence = oof_occurrence[image_id]
        oof_rows.append(row_lookup[(image_id, occurrence)])
        oof_occurrence[image_id] += 1
    oof_rows = np.asarray(oof_rows, dtype=np.int64)
    if not np.array_equal(y_all[oof_rows], y):
        raise RuntimeError("training crop rows do not align with OOF labels")

    with (SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv").open(
            "r", encoding="utf-8-sig", newline="") as f:
        group_map = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    groups_all = np.asarray([group_map[i] for i in ids_all])
    groups = groups_all[oof_rows]

    # Strict group holdout: remove every gallery crop from the query's source group.
    oof_similarity = np.full(len(y), np.nan, np.float32)
    oof_neighbor_y = np.full(len(y), 255, np.uint8)
    oof_neighbor_group = np.full(len(y), "", dtype="U8")
    intra_similarity = np.full(len(y), np.nan, np.float32)
    intra_neighbor_oof_index = np.full(len(y), -1, np.int64)
    for group in sorted(np.unique(groups)):
        q = np.flatnonzero(groups == group)
        bank_rows = np.flatnonzero(groups_all != group)
        sim, local = cuda_top1(train_features[oof_rows[q]], train_features[bank_rows])
        neighbors = bank_rows[local]
        oof_similarity[q] = sim
        oof_neighbor_y[q] = y_all[neighbors]
        oof_neighbor_group[q] = groups_all[neighbors]
        same_group_oof = q
        sim_in, local_in = cuda_top1(train_features[oof_rows[q]], train_features[oof_rows[same_group_oof]],
                                     ids[q], ids[same_group_oof])
        intra_similarity[q] = sim_in
        intra_neighbor_oof_index[q] = same_group_oof[local_in]

    matched = oof_similarity >= SIM_THRESHOLD
    transferred = np.where(matched, oof_neighbor_y.astype(np.float64), pair_rank)
    candidate_pair_rank = (1 - RETRIEVAL_BLEND) * pair_rank + RETRIEVAL_BLEND * transferred
    intra_neighbor_rank = np.empty(len(y), dtype=np.float64)
    for fold in sorted(np.unique(folds)):
        fm = folds == fold
        intra_neighbor_rank[fm] = rank01(pair_rank[intra_neighbor_oof_index[fm]])
    intra_matched = intra_similarity >= SIM_THRESHOLD
    intra_transferred = np.where(intra_matched, intra_neighbor_rank, pair_rank)
    intra_candidate_rank = ((1 - RETRIEVAL_BLEND) * pair_rank
                            + RETRIEVAL_BLEND * intra_transferred)
    intra_max_rank = np.where(intra_matched, np.maximum(pair_rank, intra_neighbor_rank), pair_rank)
    guard = base["claude_rank"].astype(np.float64)
    incumbent = base["incumbent_rank"].astype(np.float64)
    baseline_selected, policy = policy_selection(y, guard, incumbent, pair_rank)
    candidate_selected, _ = policy_selection(y, guard, incumbent, candidate_pair_rank)
    intra_selected, _ = policy_selection(y, guard, incumbent, intra_candidate_rank)
    intra_max_selected, _ = policy_selection(y, guard, incumbent, intra_max_rank)

    group_notes = {}
    for group in sorted(np.unique(groups)):
        gm = groups == group
        gm_pos = gm & (y == 1)
        positive_neighbor = gm_pos & matched & (oof_neighbor_y == 1)
        high_match = gm & matched
        igm = groups == group
        ig_pos = igm & (y == 1)
        intra_pos_match = ig_pos & intra_matched & (y[intra_neighbor_oof_index] == 1)
        group_notes[group] = {
            "rows": int(gm.sum()),
            "positives": int(y[gm].sum()),
            "high_similarity_matches": int(high_match.sum()),
            "high_similarity_match_rate": float(high_match.mean()),
            "positive_query_recall_with_positive_gallery_match": (
                float(positive_neighbor.sum() / gm_pos.sum()) if gm_pos.any() else None
            ),
            "positive_label_precision_among_high_similarity_matches": (
                float(y[high_match].mean()) if high_match.any() else None
            ),
            "mean_query_similarity": float(oof_similarity[gm].mean()),
            "neighbor_groups": dict(Counter(oof_neighbor_group[gm].tolist())),
            "within_group_top1_similarity": summarize_similarity(intra_similarity[igm]),
            "within_group_high_match_fraction": float(intra_matched[igm].mean()),
            "within_group_positive_retrieval_recall": (
                float(intra_pos_match.sum() / ig_pos.sum()) if ig_pos.any() else None
            ),
        }

    # Extract held-out test crops with the same crop builder used by the panel models.
    raw = json.loads(RAW_IN.read_text(encoding="utf-8"))
    test_crops = []
    test_images = []
    test_object_indices = []
    test_count = 0
    for image, objects in raw.items():
        if "/IR/" not in image:
            continue
        chosen = [(i, obj) for i, obj in enumerate(objects)
                  if obj.get("color", False) and len(obj.get("points", [])) >= 3]
        if not chosen:
            continue
        image_path = SOURCE / "9_30_test_set" / Path(*image.split("/"))
        gray = H.read_gray(str(image_path))
        polygons = [obj["points"] for _, obj in chosen]
        median, std = H.image_stats(gray, polygons)
        crops = np.stack([H.make_input(gray, polygon, median, std) for polygon in polygons])
        test_crops.extend(crops[:, 2])
        test_images.extend([image] * len(chosen))
        test_object_indices.extend([i for i, _ in chosen])
        test_count += len(chosen)
    test_features = fingerprints(np.asarray(test_crops, dtype=np.float32))
    test_similarity, test_neighbor_local = cuda_top1(test_features, train_features)
    test_neighbor_y = y_all[test_neighbor_local]
    test_neighbor_group = groups_all[test_neighbor_local]
    test_matched = test_similarity >= SIM_THRESHOLD
    test_images_array = np.asarray(test_images)
    test_test_similarity, test_test_neighbor = cuda_top1(
        test_features, test_features, test_images_array, test_images_array
    )

    output = {
        "method": "centered normalized full-resolution raw thermal crop cosine; strict training OOF gallery excludes the entire query source group; test query gallery uses all labeled training rows",
        "fixed_similarity_threshold": SIM_THRESHOLD,
        "fixed_retrieval_blend": RETRIEVAL_BLEND,
        "policy": policy,
        "baseline": summarize(y, folds, baseline_selected, pair_rank),
        "candidate": summarize(y, folds, candidate_selected, candidate_pair_rank),
        "within_group_transductive_candidate": summarize(y, folds, intra_selected, intra_candidate_rank),
        "within_group_max_pool_candidate": summarize(y, folds, intra_max_selected, intra_max_rank),
        "oof_similarity": summarize_similarity(oof_similarity),
        "oof_high_similarity_match_fraction": float(matched.mean()),
        "oof_positive_retrieval_recall": float(np.mean(oof_neighbor_y[y == 1] == 1)),
        "oof_high_similarity_label_precision": (
            float(y[matched].mean()) if matched.any() else None
        ),
        "oof_by_source_group": group_notes,
        "within_group_neighbor_similarity": summarize_similarity(intra_similarity),
        "within_group_high_similarity_match_fraction": float(intra_matched.mean()),
        "within_group_positive_neighbor_recall": float(
            np.mean(y[intra_neighbor_oof_index[y == 1]] == 1)
        ),
        "test_rows": int(test_count),
        "test_similarity_to_training": summarize_similarity(test_similarity),
        "test_high_similarity_match_fraction": float(test_matched.mean()),
        "test_neighbor_positive_fraction_among_matches": (
            float(test_neighbor_y[test_matched].mean()) if test_matched.any() else None
        ),
        "test_neighbor_source_groups_among_matches": dict(
            Counter(test_neighbor_group[test_matched].tolist())
        ),
        "test_to_test_cross_frame_similarity": summarize_similarity(test_test_similarity),
        "test_to_test_high_similarity_match_fraction": float(
            np.mean(test_test_similarity >= SIM_THRESHOLD)
        ),
        "test_note": "Similarity distribution is an unlabeled overlap diagnostic only. No test label is accessed, no candidate submission is built, and the retrieval signal is not promoted unless strict group-OOF improves the fixed-quota score robustly.",
    }
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        OUT_NPZ, y=y, fold_ids=folds, group=groups, oof_similarity=oof_similarity,
        neighbor_y=oof_neighbor_y, neighbor_group=oof_neighbor_group,
        pair_rank=pair_rank, candidate_pair_rank=candidate_pair_rank,
        intra_similarity=intra_similarity, intra_neighbor_oof_index=intra_neighbor_oof_index,
        intra_candidate_pair_rank=intra_candidate_rank, intra_max_pair_rank=intra_max_rank,
        test_similarity=test_similarity, test_neighbor_y=test_neighbor_y,
        test_neighbor_group=test_neighbor_group,
        test_test_similarity=test_test_similarity, test_test_neighbor=test_test_neighbor,
        test_image=test_images_array, test_object_index=np.asarray(test_object_indices),
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
