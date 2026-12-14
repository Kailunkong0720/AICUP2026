"""Group-held-out normal-subspace residual pilot using cached AnyThermal features.

This is a pooled-feature adaptation of SubspaceAD: fit a low-rank subspace only
on known normal panels outside each held-out acquisition group, then rank the
held-out panels by reconstruction residual. It is intentionally a screening
experiment; it does not use the public leaderboard to choose settings.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
RESULTS = ROOT / "results"
FEATURES = ROOT / "cache" / "anythermal_pv_panel_features_v1.npz"
BASE = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
META = RESULTS / "pv_size_conditional_rank_oof_features.npz"
PAIR_FILES = [
    RESULTS / "pv_nested_group_pairwise_full_oof_scores.npz",
    RESULTS / "pv_nested_group_pairwise_full_oof_seed48_scores.npz",
    RESULTS / "pv_nested_group_pairwise_full_oof_seed49_scores.npz",
    RESULTS / "pv_nested_group_pairwise_ckptbce_seed51_scores.npz",
]
OUT_JSON = RESULTS / "pv_anythermal_subspace_oof.json"
OUT_NPZ = RESULTS / "pv_anythermal_subspace_oof_scores.npz"
RATE = 900 / 16377
PROTECTED_SHARE = 790 / 900
POOL = 1400
SWAPS = 17
PCA_COMPONENTS = 32  # predeclared low-rank setting for this pilot
RANDOM_STATE = 20261025


def rank01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return np.full(len(values), 0.5, dtype=np.float64)
    return (rankdata(values, method="average") - 1) / (len(values) - 1)


def load_group_map() -> dict[str, str]:
    path = SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return {r["frame_id"]: r["group"] for r in csv.DictReader(f)}


def occurrence_keys(ids: np.ndarray) -> list[tuple[str, int]]:
    """Disambiguate the several panel objects that belong to the same frame."""
    counts: dict[str, int] = {}
    keys = []
    for value in ids.astype(str):
        occurrence = counts.get(value, 0)
        keys.append((value, occurrence))
        counts[value] = occurrence + 1
    return keys


def residual_scores(train: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, dict]:
    n_components = min(PCA_COMPONENTS, train.shape[0] - 1, train.shape[1] - 1)
    if n_components < 2:
        raise RuntimeError(f"too few training normals for PCA: {train.shape}")
    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        n_oversamples=10,
        iterated_power=3,
        random_state=RANDOM_STATE,
    )
    pca.fit(train)
    center = pca.mean_.astype(np.float32, copy=False)
    components = pca.components_.astype(np.float32, copy=False)
    centered = valid.astype(np.float32, copy=False) - center
    projected = centered @ components.T
    reconstructed = projected @ components
    residual = centered - reconstructed
    scores = np.linalg.norm(residual, axis=1)
    return scores.astype(np.float64), {
        "train_normals": int(len(train)),
        "components": int(n_components),
        "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
    }


def selected(y: np.ndarray, guard: np.ndarray, score: np.ndarray) -> np.ndarray:
    quota = round(len(y) * RATE)
    core = min(quota, round(quota * PROTECTED_SHARE))
    pool = min(len(y), max(core, round(len(y) * POOL / 16377)))
    guard_order = np.argsort(-guard, kind="stable")
    core_idx = guard_order[:core]
    available = guard_order[core:pool]
    rest = available[np.argsort(-score[available], kind="stable")[:quota-core]]
    return np.r_[core_idx, rest]


def partial_candidate(y, guard, incumbent, pair_rank, anomaly_rank):
    baseline = selected(y, guard, incumbent)
    current_mix = 0.743 * incumbent + 0.257 * pair_rank
    full_current = selected(y, guard, current_mix)
    add_current = np.setdiff1d(full_current, baseline)
    rem_current = np.setdiff1d(baseline, full_current)
    add_current = add_current[np.argsort(-current_mix[add_current], kind="stable")]
    rem_current = rem_current[np.argsort(current_mix[rem_current], kind="stable")]
    reference = np.r_[np.setdiff1d(baseline, rem_current[:SWAPS]), add_current[:SWAPS]]

    # A 5% anomaly cue replaces 5 percentage points of the pairwise cue. This
    # keeps the overall incumbent weight fixed and avoids fitting a blend grid.
    candidate_mix = 0.743 * incumbent + 0.207 * pair_rank + 0.05 * anomaly_rank
    full_candidate = selected(y, guard, candidate_mix)
    add_candidate = np.setdiff1d(full_candidate, baseline)
    rem_candidate = np.setdiff1d(baseline, full_candidate)
    add_candidate = add_candidate[np.argsort(-candidate_mix[add_candidate], kind="stable")]
    rem_candidate = rem_candidate[np.argsort(candidate_mix[rem_candidate], kind="stable")]
    candidate = np.r_[np.setdiff1d(baseline, rem_candidate[:SWAPS]), add_candidate[:SWAPS]]
    return reference, candidate, current_mix, candidate_mix


def selection_metrics(y: np.ndarray, idx: np.ndarray, folds: np.ndarray) -> dict:
    return {
        "true_positives": int(y[idx].sum()),
        "selected": int(len(idx)),
        "fold_true_positives": [int(y[idx[folds[idx] == f]].sum()) for f in (0, 1, 2)],
    }


def main() -> None:
    z = np.load(FEATURES, allow_pickle=False)
    feature_ids = z["ids"].astype(str)
    feature_y = z["y"].astype(np.uint8)
    # The cache stores [CLS, patch-mean, patch-max], each normalized separately.
    # Patch-max is used as a compact anomaly-sensitive representation.
    x = z["pseudo_color"][:, 2, :].astype(np.float32)
    feature_keys = occurrence_keys(feature_ids)
    feature_row = {key: i for i, key in enumerate(feature_keys)}
    if len(feature_row) != len(feature_ids):
        raise RuntimeError("duplicate (frame ID, panel occurrence) keys in cached features")
    group_map = load_group_map()
    missing = sorted(set(feature_ids) - set(group_map))
    if missing:
        raise RuntimeError(f"missing acquisition groups for cached IDs: {missing[:5]}")
    groups = np.asarray([group_map[i] for i in feature_ids], dtype="U8")
    group_names = sorted(np.unique(groups).tolist())

    # Strict leave-one-acquisition-group-out evaluation, including groups with
    # no positives. PCA sees only known-normal training panels from other groups.
    group_outputs = []
    raw_oof = np.full(len(feature_ids), np.nan, dtype=np.float64)
    oof_metrics = {}
    for group in group_names:
        valid = groups == group
        train = (groups != group) & (feature_y == 0)
        scores, fit_info = residual_scores(x[train], x[valid])
        raw_oof[valid] = scores
        positives = int(feature_y[valid].sum())
        top_k = max(1, round(valid.sum() * RATE))
        order = np.argsort(-scores, kind="stable")
        tp = int(feature_y[valid][order[:top_k]].sum())
        result = {
            "group": group,
            "n": int(valid.sum()),
            "positives": positives,
            "top_rate_k": int(top_k),
            "tp_at_group_quota": tp,
            "recall_at_group_quota": float(tp / positives) if positives else None,
            "average_precision": float(average_precision_score(feature_y[valid], scores)) if positives else None,
            "residual_p50": float(np.quantile(scores, 0.50)),
            "residual_p95": float(np.quantile(scores, 0.95)),
            "residual_p99": float(np.quantile(scores, 0.99)),
            "fit": fit_info,
        }
        group_outputs.append(result)
        print(json.dumps({k: result[k] for k in ("group", "n", "positives", "tp_at_group_quota", "average_precision", "residual_p95", "residual_p99")}, ensure_ascii=False), flush=True)

    # Map the existing three-fold baseline to this feature cache by immutable ID.
    base = np.load(BASE, allow_pickle=False)
    meta = np.load(META, allow_pickle=False)
    oof_ids = meta["ids"].astype(str)
    try:
        fi = np.asarray([feature_row[key] for key in occurrence_keys(oof_ids)], dtype=np.int64)
    except KeyError as exc:
        raise RuntimeError(f"OOF row missing from feature cache: {exc}") from exc
    y = base["y"].astype(np.uint8)
    if not np.array_equal(y, feature_y[fi]):
        raise RuntimeError("AnyThermal labels do not align with incumbent OOF rows")
    folds = meta["fold_ids"].astype(np.uint8)
    guard = base["claude_rank"].astype(np.float64)
    incumbent = base["incumbent_rank"].astype(np.float64)

    pair_ranks = []
    for path in PAIR_FILES:
        p = np.load(path, allow_pickle=False)
        if not np.array_equal(p["y"].astype(np.uint8), y) or not np.array_equal(p["fold_ids"].astype(np.uint8), folds):
            raise RuntimeError(f"pairwise OOF order mismatch in {path.name}")
        raw = p["erm_color_oof"].astype(np.float64)
        rank = np.empty_like(raw)
        for f in (0, 1, 2):
            mask = folds == f
            rank[mask] = rank01(raw[mask])
        pair_ranks.append(rank)
    pair_rank = np.mean(pair_ranks, axis=0)

    anomaly = raw_oof[fi]
    if not np.isfinite(anomaly).all():
        raise RuntimeError("missing LOOG anomaly score for an OOF row")
    anomaly_rank = np.empty_like(anomaly)
    for f in (0, 1, 2):
        mask = folds == f
        anomaly_rank[mask] = rank01(anomaly[mask])

    reference, candidate, current_mix, candidate_mix = partial_candidate(
        y, guard, incumbent, pair_rank, anomaly_rank
    )
    reference_metrics = selection_metrics(y, reference, folds)
    candidate_metrics = selection_metrics(y, candidate, folds)
    per_fold = []
    for f in (0, 1, 2):
        mask = folds == f
        per_fold.append({
            "fold": f,
            "panels": int(mask.sum()),
            "positives": int(y[mask].sum()),
            "subspace_ap": float(average_precision_score(y[mask], anomaly_rank[mask])),
            "pairwise_ap": float(average_precision_score(y[mask], pair_rank[mask])),
        })

    output = {
        "method": "AnyThermal DINOv2-B/14 pseudo-color patch-max embeddings; PCA residual from 32-component normal-only subspace, refit leaving out each acquisition group; 5% cue pilot replacing part of pairwise score",
        "features": str(FEATURES),
        "n_features": int(len(feature_ids)),
        "groups": group_outputs,
        "three_fold_oof": {
            "labels": int(len(y)),
            "positives": int(y.sum()),
            "folds": per_fold,
            "pairwise_alpha0257_top17_reference": reference_metrics,
            "subspace_alpha005_top17_candidate": candidate_metrics,
            "delta_true_positives": int(candidate_metrics["true_positives"] - reference_metrics["true_positives"]),
            "fixed_blend": {"incumbent": 0.743, "pairwise": 0.207, "subspace": 0.05, "partial_swaps": SWAPS, "pool": POOL, "protected_core_share": PROTECTED_SHARE},
        },
        "overfit_controls": [
            "each test acquisition group is excluded entirely from PCA fitting",
            "known positive panels are excluded from every PCA fit",
            "one component count and one 5% blend were fixed before evaluation",
            "all negative-only groups are reported as domain-shift/false-alarm diagnostics",
            "leaderboard score was not used to select PCA dimension or blend weight",
        ],
        "limitations": [
            "uses pooled patch-max descriptors rather than the full spatial patch-token maps in SubspaceAD",
            "existing classifier OOF still has only three broad folds and earlier checkpoint-selection caveats",
            "this validation proxy cannot establish an AIDEA leaderboard improvement",
        ],
    }
    OUT_JSON.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        OUT_NPZ,
        ids=feature_ids.astype("U16"),
        labels=feature_y,
        groups=groups,
        subspace_residual=raw_oof.astype(np.float32),
        oof_ids=oof_ids.astype("U16"),
        oof_folds=folds,
        oof_subspace_rank=anomaly_rank.astype(np.float32),
        oof_pairwise_rank=pair_rank.astype(np.float32),
        reference_selected=np.isin(np.arange(len(y)), reference),
        candidate_selected=np.isin(np.arange(len(y)), candidate),
    )
    print(json.dumps({"reference": reference_metrics, "candidate": candidate_metrics, "delta": output["three_fold_oof"]["delta_true_positives"], "saved": str(OUT_JSON)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
