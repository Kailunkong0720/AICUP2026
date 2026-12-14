"""Screen same-acquisition-group cross-frame panel retrieval on frozen OOF scores.

The retrieval bank is restricted to unlabeled rows from the same held-out source
group, with same-frame candidates removed. A fixed top-1 cosine neighbor rank is
blended at 5% into the existing four-seed pairwise rank. No model is trained.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
FEATURES = ROOT / "cache" / "m_specgene_pv_panel_features_v1.npz"
BASE = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
META = RESULTS / "pv_size_conditional_rank_oof_features.npz"
PAIR = RESULTS / "pv_pairwise_seed_consensus_oof_scores.npz"
OUT = RESULTS / "pv_same_group_panel_neighbor_oof.json"
OUT_NPZ = RESULTS / "pv_same_group_panel_neighbor_oof_scores.npz"

BLEND = 0.05
BLOCK = 256

sys.path.insert(0, str(SOURCE / "work"))
import hotspot_cls as H  # noqa: E402
from eval_pv_pairwise_seed_consensus_oof import policy_selection, summarize  # noqa: E402
from eval_pv_group_crossfit_stack_oof import rank01  # noqa: E402


def main() -> None:
    cache = np.load(FEATURES, allow_pickle=False)
    features_all = cache["features"].astype(np.float32)
    ids_all = cache["ids"].astype(str)
    y_all = cache["y"].astype(np.uint8)
    norms = np.linalg.norm(features_all, axis=1, keepdims=True).clip(1e-12)
    features_all = features_all / norms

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

    feature_occurrence = defaultdict(int)
    feature_lookup = {}
    for row, image_id in enumerate(ids_all):
        occurrence = feature_occurrence[image_id]
        feature_lookup[(image_id, occurrence)] = row
        feature_occurrence[image_id] += 1
    oof_occurrence = defaultdict(int)
    feature_rows = []
    for image_id in ids:
        occurrence = oof_occurrence[image_id]
        feature_rows.append(feature_lookup[(image_id, occurrence)])
        oof_occurrence[image_id] += 1
    feature_rows = np.asarray(feature_rows, dtype=np.int64)
    features, feature_y = features_all[feature_rows], y_all[feature_rows]
    if not np.array_equal(feature_y, y):
        raise RuntimeError("frozen feature rows are not aligned with OOF panel rows")

    with (SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv").open(
            "r", encoding="utf-8-sig", newline="") as f:
        group_map = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    groups = np.asarray([group_map[i] for i in ids])

    neighbor_index = np.full(len(y), -1, np.int32)
    neighbor_similarity = np.full(len(y), np.nan, np.float32)
    for group in sorted(np.unique(groups)):
        rows = np.flatnonzero(groups == group)
        if len(np.unique(ids[rows])) < 2:
            continue
        bank = features[rows]
        for start in range(0, len(rows), BLOCK):
            qrows = rows[start:start + BLOCK]
            sim = features[qrows] @ bank.T
            same_frame = ids[qrows, None] == ids[rows][None, :]
            sim[same_frame] = -np.inf
            best = np.argmax(sim, axis=1)
            neighbor_index[qrows] = rows[best]
            neighbor_similarity[qrows] = sim[np.arange(len(qrows)), best]

    valid = neighbor_index >= 0
    if not valid.all():
        raise RuntimeError("at least one OOF row has no cross-frame same-group neighbor")
    if np.any(groups[neighbor_index] != groups) or np.any(ids[neighbor_index] == ids):
        raise RuntimeError("neighbor crossed a source group or same-frame boundary")

    neighbor_rank = np.empty(len(y), dtype=np.float64)
    for fold in sorted(np.unique(folds)):
        fm = folds == fold
        neighbor_rank[fm] = rank01(pair_rank[neighbor_index[fm]])

    candidate_pair_rank = (1 - BLEND) * pair_rank + BLEND * neighbor_rank
    guard = base["claude_rank"].astype(np.float64)
    incumbent = base["incumbent_rank"].astype(np.float64)
    baseline_selected, policy = policy_selection(y, guard, incumbent, pair_rank)
    candidate_selected, _ = policy_selection(y, guard, incumbent, candidate_pair_rank)

    group_results = {}
    for group in sorted(np.unique(groups)):
        gm = groups == group
        group_results[group] = {
            "rows": int(gm.sum()),
            "positives": int(y[gm].sum()),
            "top1_neighbor_label_agreement": float(np.mean(y[gm] == y[neighbor_index[gm]])),
            "top1_neighbor_hotspot_recall": (
                float(np.mean(y[neighbor_index[gm][y[gm] == 1]] == 1))
                if y[gm].sum() else None
            ),
            "mean_cosine": float(np.mean(neighbor_similarity[gm])),
            "p10_cosine": float(np.quantile(neighbor_similarity[gm], 0.10)),
            "above_095_cosine": float(np.mean(neighbor_similarity[gm] >= 0.95)),
        }

    output = {
        "method": "same-source-group top-1 M-SpecGene cosine neighbor from a different frame; neighbor uses its own cross-fitted pairwise rank",
        "fixed_neighbor_blend": BLEND,
        "policy": policy,
        "baseline": summarize(y, folds, baseline_selected, pair_rank),
        "candidate": summarize(y, folds, candidate_selected, candidate_pair_rank),
        "neighbor_label_agreement": float(np.mean(y == y[neighbor_index])),
        "neighbor_similarity": {
            "mean": float(np.mean(neighbor_similarity)),
            "p10": float(np.quantile(neighbor_similarity, 0.10)),
            "median": float(np.median(neighbor_similarity)),
            "p90": float(np.quantile(neighbor_similarity, 0.90)),
            "share_at_least_0_95": float(np.mean(neighbor_similarity >= 0.95)),
        },
        "group_diagnostics": group_results,
        "limitations": "OOF uses explicit source groups to restrict retrieval; test-time deployment needs an equivalent group partition or this procedure is not directly comparable.",
    }
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(OUT_NPZ, y=y, fold_ids=folds, neighbor_index=neighbor_index,
                        neighbor_cosine=neighbor_similarity, pair_rank=pair_rank,
                        neighbor_rank=neighbor_rank, candidate_pair_rank=candidate_pair_rank)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
