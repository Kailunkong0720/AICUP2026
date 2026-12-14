"""Group-held-out logistic probe on frozen M-SpecGene thermal embeddings.

The encoder is frozen. A single strongly regularized L2 probe (C=0.1) is fit
per acquisition fold with equal total weight per training group and class.
No hyperparameter is selected from the outer-fold results.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

import eval_mspecgene_knn_oof as common


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
FEATURES = ROOT / "cache" / "m_specgene_pv_panel_features_v1.npz"
BASE = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
PAIRWISE = RESULTS / "pv_pairwise_rotation_tta_oof_scores.npz"
OUT = RESULTS / "pv_mspecgene_linear_probe_oof.json"
OUT_NPZ = RESULTS / "pv_mspecgene_linear_probe_oof_scores.npz"

C = 0.1
PAIRWISE_ALPHA = 0.257
PROBE_ALPHA = 0.05


def group_class_weights(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Each observed (group, class) cell gets equal total fitting weight."""
    cells = [(g, cls) for g in np.unique(groups) for cls in (0, 1)
             if np.any((groups == g) & (y == cls))]
    weight = np.zeros(len(y), dtype=np.float64)
    for g, cls in cells:
        mask = (groups == g) & (y == cls)
        weight[mask] = 1.0 / (len(cells) * int(mask.sum()))
    # Scale the total sample weight to the conventional sample-count scale;
    # this keeps sklearn's C interpretable while preserving cell balance.
    return weight * len(y)


def fit_fold(features: np.ndarray, y: np.ndarray, groups: np.ndarray,
             train: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, dict]:
    x_train = features[train]
    y_train = y[train]
    group_train = groups[train]
    sample_weight = group_class_weights(y_train, group_train)
    model = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=1000,
                              tol=1e-7, random_state=0)
    model.fit(x_train, y_train, sample_weight=sample_weight)
    score = model.decision_function(features[valid]).astype(np.float32)
    return score, {
        "training_groups": sorted(np.unique(group_train).tolist()),
        "positive_groups": sorted(np.unique(group_train[y_train == 1]).tolist()),
        "negative_groups": sorted(np.unique(group_train[y_train == 0]).tolist()),
        "n_train": int(train.sum()),
        "positive_train": int(y_train.sum()),
        "C": C,
        "iterations": model.n_iter_.astype(int).tolist(),
        "coefficient_norm": float(np.linalg.norm(model.coef_)),
    }


def main() -> None:
    data = np.load(FEATURES, allow_pickle=False)
    ids = data["ids"].astype(str)
    x = data["features"].astype(np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    y = data["y"].astype(np.uint8)
    folds_json = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    fold_for_id = {ident: int(fold) for fold, image_ids in folds_json.items()
                   for ident in image_ids}
    with (SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv").open(
            "r", encoding="utf-8-sig", newline="") as f:
        group_for_id = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    folds_all = np.asarray([fold_for_id[i] for i in ids], dtype=np.uint8)
    groups_all = np.asarray([group_for_id[i] for i in ids])

    base = np.load(BASE, allow_pickle=False)
    pair = np.load(PAIRWISE, allow_pickle=False)
    oof_rows = np.concatenate([np.flatnonzero(folds_all == k) for k in range(3)])
    y_oof = y[oof_rows]
    folds = folds_all[oof_rows]
    groups = groups_all[oof_rows]
    if not np.array_equal(y_oof, base["y"].astype(np.uint8)):
        raise RuntimeError("frozen feature labels do not align with incumbent OOF")
    if not np.array_equal(y_oof, pair["y"].astype(np.uint8)):
        raise RuntimeError("frozen feature labels do not align with pairwise OOF")
    if not np.array_equal(folds, pair["fold_ids"].astype(np.uint8)):
        raise RuntimeError("frozen feature folds do not align with pairwise OOF")

    score_all = np.full(len(y), np.nan, dtype=np.float32)
    fold_notes = []
    for fold in range(4):
        valid = folds_all == fold
        train = ~valid
        prediction, fit_note = fit_fold(x, y, groups_all, train, valid)
        score_all[valid] = prediction
        fold_notes.append({
            "fold": fold,
            "groups": sorted(np.unique(groups_all[valid]).tolist()),
            "panels": int(valid.sum()),
            "positives": int(y[valid].sum()),
            "probe_ap": (float(average_precision_score(y[valid], prediction))
                         if y[valid].sum() else None),
            "score_quantiles": np.quantile(prediction, [0.5, 0.9, 0.99, 0.999]).round(6).tolist(),
            "fit": fit_note,
            "note": "negative-only fold is a false-alarm diagnostic; it is not in pooled TP metric"
                    if not y[valid].sum() else None,
        })

    # Compare the single fixed 5% probe blend with the same fold-specific rank
    # and 17-swap policy used by the previous frozen-feature screen.
    incumbent = base["incumbent_rank"].astype(np.float64)
    guard = base["claude_rank"].astype(np.float64)
    pair_rank = np.empty(len(y_oof), dtype=np.float64)
    probe_rank = np.empty(len(y_oof), dtype=np.float64)
    for fold in range(3):
        mask = folds == fold
        pair_rank[mask] = common.rank01(pair["mean_probabilities_identity"][mask])
        probe_rank[mask] = common.rank01(score_all[oof_rows][mask])
    current_score = (1 - PAIRWISE_ALPHA) * incumbent + PAIRWISE_ALPHA * pair_rank
    candidate_score = (1 - PROBE_ALPHA) * current_score + PROBE_ALPHA * probe_rank
    chosen_base = common.partial_swap(y_oof, guard, incumbent, current_score)
    chosen_candidate = common.partial_swap(y_oof, guard, incumbent, candidate_score)
    fold_tp = []
    for fold, note in enumerate(fold_notes[:3]):
        btp = int(y_oof[chosen_base][folds[chosen_base] == fold].sum())
        ctp = int(y_oof[chosen_candidate][folds[chosen_candidate] == fold].sum())
        note["pairwise_blend_ap"] = float(average_precision_score(
            y_oof[folds == fold], current_score[folds == fold]))
        note["probe_blend_ap"] = float(average_precision_score(
            y_oof[folds == fold], candidate_score[folds == fold]))
        note["baseline_global_quota_tp"] = btp
        note["candidate_global_quota_tp"] = ctp
        note["delta_global_quota_tp"] = ctp - btp
        fold_tp.append( [btp, ctp] )

    output = {
        "method": "frozen ICCV-2025 M-SpecGene thermal ViT-B embeddings; group/class-balanced L2 logistic probe",
        "n_oof": int(len(y_oof)),
        "positives": int(y_oof.sum()),
        "feature": "L2-normalized mean final ViT patch token from grayscale thermal panels",
        "outer_validation": "leave one acquisition fold out; no outer-fold tuning",
        "fit_policy": "equal total weight for each observed training group/class cell; frozen encoder",
        "hyperparameters": {"C": C, "solver": "lbfgs", "pairwise_rank_weight": PAIRWISE_ALPHA,
                            "probe_rank_weight": PROBE_ALPHA, "partial_swaps": 17},
        "baseline": {"tp": int(y_oof[chosen_base].sum()), "quota": int(len(chosen_base)),
                     "fold_tp": [x[0] for x in fold_tp]},
        "candidate": {"tp": int(y_oof[chosen_candidate].sum()), "quota": int(len(chosen_candidate)),
                      "fold_tp": [x[1] for x in fold_tp]},
        "fold_diagnostics": fold_notes,
        "interpretation": "This is a training-set proxy only; it cannot establish leaderboard gain."
    }
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(OUT_NPZ, y=y_oof, fold_ids=folds, groups=groups,
                        probe_score_oof=score_all[oof_rows], probe_rank_oof=probe_rank,
                        candidate_rank_oof=candidate_score)
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
