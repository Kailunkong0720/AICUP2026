"""Cross-fit a frozen M-SpecGene thermal-feature, group-balanced k-NN ranker.

No model parameters or neighbor weights are fitted. All predictions for each
acquisition fold use a neighbor bank that excludes that entire fold.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
FEATURES = ROOT / "cache" / "m_specgene_pv_panel_features_v1.npz"
BASE = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
PAIRWISE = RESULTS / "pv_pairwise_rotation_tta_oof_scores.npz"
OUT = RESULTS / "pv_mspecgene_knn_oof.json"
OUT_NPZ = RESULTS / "pv_mspecgene_knn_oof_scores.npz"

FOLDS = ("0", "1", "2", "3")
K = 5
ALPHA_PAIRWISE = 0.257
ALPHA_KNN = 0.05
KEEP_SWAPS = 17
RATE = 900 / 16377
CORE_SHARE = 790 / 900
POOL_SHARE = 1400 / 16377
QUERY_BATCH = 256


def rank01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return np.full(len(values), 0.5)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64) / (len(values) - 1)
    return ranks


def select(y: np.ndarray, guard: np.ndarray, score: np.ndarray) -> np.ndarray:
    n = len(y)
    quota = max(1, round(n * RATE))
    core = min(quota, round(quota * CORE_SHARE))
    pool = max(core, min(n, round(n * POOL_SHARE)))
    order = np.argsort(-guard, kind="stable")
    protected = order[:core]
    available = order[core:pool]
    rest = available[np.argsort(-score[available], kind="stable")[:quota-core]]
    return np.r_[protected, rest]


def partial_swap(y: np.ndarray, guard: np.ndarray, baseline: np.ndarray,
                 candidate: np.ndarray) -> np.ndarray:
    base = select(y, guard, baseline)
    full = select(y, guard, candidate)
    additions = np.setdiff1d(full, base)
    removals = np.setdiff1d(base, full)
    additions = additions[np.argsort(-candidate[additions], kind="stable")]
    removals = removals[np.argsort(candidate[removals], kind="stable")]
    if min(len(additions), len(removals)) < KEEP_SWAPS:
        raise RuntimeError("candidate does not support the predeclared 17-swap policy")
    return np.r_[np.setdiff1d(base, removals[:KEEP_SWAPS]), additions[:KEEP_SWAPS]]


def knn_scores(features: np.ndarray, y: np.ndarray, groups: np.ndarray,
               train: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, dict]:
    """Mean top-5 cosine similarity per group/class; average groups equally."""
    query = features[valid]
    pos_total = np.zeros(len(query), dtype=np.float32)
    neg_total = np.zeros(len(query), dtype=np.float32)
    pos_group_count = neg_group_count = 0
    group_notes = []
    train_groups = sorted(np.unique(groups[train]).tolist())
    for group in train_groups:
        in_group = train & (groups == group)
        stats = {"group": group}
        for label, accumulator in ((1, "pos"), (0, "neg")):
            bank = features[in_group & (y == label)]
            if not len(bank):
                continue
            k = min(K, len(bank))
            out = pos_total if accumulator == "pos" else neg_total
            count = len(query)
            sim_mean = np.empty(count, dtype=np.float32)
            for start in range(0, count, QUERY_BATCH):
                sims = query[start:start+QUERY_BATCH] @ bank.T
                top = np.partition(sims, sims.shape[1] - k, axis=1)[:, -k:]
                sim_mean[start:start+len(top)] = top.mean(axis=1)
            out += sim_mean
            if accumulator == "pos":
                pos_group_count += 1
                stats["positive_rows"] = int(len(bank))
            else:
                neg_group_count += 1
                stats["negative_rows"] = int(len(bank))
        group_notes.append(stats)
    if not pos_group_count or not neg_group_count:
        raise RuntimeError("k-NN bank is missing one class")
    score = pos_total / pos_group_count - neg_total / neg_group_count
    return score, {"training_groups": group_notes, "positive_groups": pos_group_count,
                   "negative_groups": neg_group_count, "k": K}


def ap(y: np.ndarray, score: np.ndarray) -> float | None:
    return float(average_precision_score(y, score)) if int(y.sum()) else None


def main() -> None:
    d = np.load(FEATURES, allow_pickle=False)
    ids_all = d["ids"].astype(str)
    features_all = d["features"].astype(np.float32)
    norms = np.linalg.norm(features_all, axis=1, keepdims=True)
    features_all = features_all / np.maximum(norms, 1e-8)
    y_all = d["y"].astype(np.uint8)
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    fold_for_id = {ident: int(fold) for fold, image_ids in foldmap.items() for ident in image_ids}
    with (SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv").open(
            "r", encoding="utf-8-sig", newline="") as f:
        group_by_id = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}

    folds_all = np.asarray([fold_for_id[i] for i in ids_all], dtype=np.uint8)
    groups_all = np.asarray([group_by_id[i] for i in ids_all])
    base = np.load(BASE, allow_pickle=False)
    pair = np.load(PAIRWISE, allow_pickle=False)
    oof_rows = np.concatenate([np.flatnonzero(folds_all == int(f)) for f in FOLDS[:3]])
    y = y_all[oof_rows]
    ids = ids_all[oof_rows]
    folds = folds_all[oof_rows]
    groups = groups_all[oof_rows]
    if not np.array_equal(y, base["y"].astype(np.uint8)) or not np.array_equal(y, pair["y"].astype(np.uint8)):
        raise RuntimeError("M-SpecGene feature row order does not match stored OOF labels")
    if not np.array_equal(folds, pair["fold_ids"].astype(np.uint8)):
        raise RuntimeError("M-SpecGene feature row order does not match stored OOF folds")

    knn = np.full(len(y), np.nan, dtype=np.float32)
    fold_notes = []
    for fold in range(4):
        valid_all = folds_all == fold
        train_all = ~valid_all
        scores, bank_note = knn_scores(features_all, y_all, groups_all, train_all, valid_all)
        if fold < 3:
            target = folds == fold
            # Row ordering of each held-out fold is the source cache ordering.
            if not np.array_equal(ids[target], ids_all[valid_all]):
                raise RuntimeError(f"fold {fold} feature and OOF row alignment differs")
            knn[target] = scores
            pair_rank = rank01(pair["mean_probabilities_identity"][target])
            incumbent = base["incumbent_rank"][target].astype(np.float64)
            knn_rank = rank01(scores)
            current_score = (1 - ALPHA_PAIRWISE) * incumbent + ALPHA_PAIRWISE * pair_rank
            candidate_score = (1 - ALPHA_KNN) * current_score + ALPHA_KNN * knn_rank
            fold_notes.append({
                "fold": fold,
                "groups": sorted(np.unique(groups[target]).tolist()),
                "panels": int(target.sum()),
                "positives": int(y[target].sum()),
                "knn_ap": ap(y[target], scores),
                "pairwise_blend_ap": ap(y[target], current_score),
                "candidate_blend_ap": ap(y[target], candidate_score),
                "bank": bank_note,
            })
        else:
            fold_notes.append({
                "fold": fold,
                "groups": sorted(np.unique(groups_all[valid_all]).tolist()),
                "panels": int(valid_all.sum()),
                "positives": int(y_all[valid_all].sum()),
                "knn_score_quantiles": np.quantile(scores, [0.5, 0.9, 0.99, 0.999]).round(6).tolist(),
                "bank": bank_note,
                "note": "negative-only fold; reported as false-alarm score distribution, not included in pooled TP metric",
            })

    # Competition-matched pooled quota metric over the positive-bearing folds.
    guard = base["claude_rank"].astype(np.float64)
    incumbent = base["incumbent_rank"].astype(np.float64)
    pair_rank = np.empty(len(y), dtype=np.float64)
    knn_rank = np.empty(len(y), dtype=np.float64)
    for fold in range(3):
        mask = folds == fold
        pair_rank[mask] = rank01(pair["mean_probabilities_identity"][mask])
        knn_rank[mask] = rank01(knn[mask])
    current_score = (1 - ALPHA_PAIRWISE) * incumbent + ALPHA_PAIRWISE * pair_rank
    candidate_score = (1 - ALPHA_KNN) * current_score + ALPHA_KNN * knn_rank
    selected_base = partial_swap(y, guard, incumbent, current_score)
    selected_candidate = partial_swap(y, guard, incumbent, candidate_score)
    for row in fold_notes:
        fold = row["fold"]
        if fold >= 3:
            continue
        base_tp = int(y[selected_base][folds[selected_base] == fold].sum())
        candidate_tp = int(y[selected_candidate][folds[selected_candidate] == fold].sum())
        row["baseline_global_quota_tp"] = base_tp
        row["candidate_global_quota_tp"] = candidate_tp
        row["delta_global_quota_tp"] = candidate_tp - base_tp
    output = {
        "method": "frozen ICCV-2025 M-SpecGene thermal ViT-B patch features; group-balanced top-5 cosine k-NN; no fine-tuning",
        "n_oof": int(len(y)),
        "positives": int(y.sum()),
        "feature": "L2-normalized mean of final ViT patch tokens from pseudo-color-derived grayscale thermal crops",
        "group_policy": "exclude the entire held-out acquisition fold; average each source group and class equally",
        "candidate_policy": {"pairwise_rank_weight": ALPHA_PAIRWISE, "knn_rank_weight": ALPHA_KNN,
                              "protected_core": 790, "pool": 1400, "partial_swaps": KEEP_SWAPS},
        "baseline": {"tp": int(y[selected_base].sum()), "quota": int(len(selected_base)),
                     "fold_tp": [int(y[selected_base[folds[selected_base] == f]].sum()) for f in range(3)]},
        "candidate": {"tp": int(y[selected_candidate].sum()), "quota": int(len(selected_candidate)),
                      "fold_tp": [int(y[selected_candidate[folds[selected_candidate] == f]].sum()) for f in range(3)]},
        "fold_diagnostics": fold_notes,
        "limitations": "three positive-bearing OOF folds reuse historical groups; improvement must be checked by acquisition fold and cannot establish leaderboard gain",
    }
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(OUT_NPZ, y=y, fold_ids=folds, groups=groups,
                        knn_score_oof=knn, knn_rank_oof=knn_rank,
                        candidate_rank_oof=candidate_score)
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
