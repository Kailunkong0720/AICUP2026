"""Full spatial-patch SubspaceAD-style anomaly pilot with source-group holdout."""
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
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
TOKEN_META = CACHE / "anythermal_pv_patch_tokens_v1.json"
TOKEN_FILE = CACHE / "anythermal_pv_patch_tokens_color_v1.npy"
BASE_FILE = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
META_FILE = RESULTS / "pv_size_conditional_rank_oof_features.npz"
PAIR_FILES = [
    RESULTS / "pv_nested_group_pairwise_full_oof_scores.npz",
    RESULTS / "pv_nested_group_pairwise_full_oof_seed48_scores.npz",
    RESULTS / "pv_nested_group_pairwise_full_oof_seed49_scores.npz",
    RESULTS / "pv_nested_group_pairwise_ckptbce_seed51_scores.npz",
]
OUT_JSON = RESULTS / "pv_anythermal_spatial_subspace_oof.json"
OUT_NPZ = RESULTS / "pv_anythermal_spatial_subspace_oof_scores.npz"
RATE = 900 / 16377
N_COMPONENTS = 32
TOKENS_PER_PANEL = 8
MAX_NORMAL_PANELS = 12000
TOP_PATCHES = 4
RANDOM_SEED = 20261027
BLEND = 0.05


def occurrence_keys(ids):
    count = {}
    out = []
    for value in ids.astype(str):
        k = count.get(value, 0)
        out.append((value, k))
        count[value] = k + 1
    return out


def load_group_map():
    path = SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return {r["frame_id"]: r["group"] for r in csv.DictReader(f)}


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    return (rankdata(x, method="average") - 1) / max(len(x) - 1, 1)


def ap(y, score):
    return float(average_precision_score(y, score)) if np.asarray(y).sum() else None


def fit_normal_subspace(features, panel_rows, seed):
    rng = np.random.default_rng(seed)
    if len(panel_rows) > MAX_NORMAL_PANELS:
        panel_rows = rng.choice(panel_rows, size=MAX_NORMAL_PANELS, replace=False)
    patch_positions = rng.integers(0, features.shape[1], size=(len(panel_rows), TOKENS_PER_PANEL))
    samples = np.asarray(features[panel_rows[:, None], patch_positions], dtype=np.float32)
    samples = samples.reshape(-1, features.shape[-1])
    pca = PCA(n_components=N_COMPONENTS, svd_solver="randomized", n_oversamples=10,
              iterated_power=3, random_state=seed)
    pca.fit(samples)
    return pca, len(panel_rows), int(len(samples))


def score_panels(features, rows, pca, batch=32):
    center = pca.mean_.astype(np.float32, copy=False)
    comp = pca.components_.astype(np.float32, copy=False)
    scores = np.empty(len(rows), dtype=np.float32)
    for start in range(0, len(rows), batch):
        ix = rows[start:start+batch]
        x = np.asarray(features[ix], dtype=np.float32)
        n, patches, width = x.shape
        x = x.reshape(-1, width) - center
        projected = x @ comp.T
        residual = x - projected @ comp
        residual_norm = np.linalg.norm(residual, axis=1).reshape(n, patches)
        top = np.partition(residual_norm, -TOP_PATCHES, axis=1)[:, -TOP_PATCHES:]
        scores[start:start+len(ix)] = top.mean(axis=1)
    return scores


def main():
    meta = json.loads(TOKEN_META.read_text(encoding="utf-8"))
    ids = np.asarray(meta["ids"], dtype="U16")
    y = np.asarray(meta["labels"], dtype=np.uint8)
    image_groups = load_group_map()
    groups = np.asarray([image_groups[v] for v in ids.astype(str)], dtype="U8")
    features = np.load(TOKEN_FILE, mmap_mode="r", allow_pickle=False)
    expected = (len(ids), 176, 768)
    if features.shape != expected or features.dtype != np.float16:
        raise RuntimeError(f"unexpected spatial token shape/dtype: {features.shape}/{features.dtype}")

    all_scores = np.full(len(y), np.nan, dtype=np.float32)
    group_rows = []
    group_names = sorted(np.unique(groups).tolist())
    for j, group in enumerate(group_names):
        valid = np.flatnonzero(groups == group)
        normal_train = np.flatnonzero((groups != group) & (y == 0))
        pca, sampled_panels, sampled_tokens = fit_normal_subspace(
            features, normal_train, RANDOM_SEED + j,
        )
        score = score_panels(features, valid, pca)
        all_scores[valid] = score
        positives = int(y[valid].sum())
        quota = max(1, round(len(valid) * RATE))
        order = np.argsort(-score, kind="stable")
        row = {
            "group": group,
            "n": int(len(valid)),
            "positives": positives,
            "quota": quota,
            "tp_at_group_quota": int(y[valid][order[:quota]].sum()),
            "recall_at_group_quota": float(y[valid][order[:quota]].sum() / positives) if positives else None,
            "average_precision": ap(y[valid], score),
            "score_p50": float(np.quantile(score, .50)),
            "score_p95": float(np.quantile(score, .95)),
            "score_p99": float(np.quantile(score, .99)),
            "normal_panels_fit": int(len(normal_train)),
            "normal_panels_sampled": sampled_panels,
            "patch_tokens_sampled": sampled_tokens,
            "components": N_COMPONENTS,
            "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        }
        group_rows.append(row)
        print(json.dumps({k: row[k] for k in ("group", "n", "positives", "tp_at_group_quota", "average_precision", "score_p95", "score_p99")}, ensure_ascii=False), flush=True)

    base = np.load(BASE_FILE, allow_pickle=False)
    fold_meta = np.load(META_FILE, allow_pickle=False)
    oof_ids = fold_meta["ids"].astype(str)
    folds = fold_meta["fold_ids"].astype(np.uint8)
    y_oof = base["y"].astype(np.uint8)
    if not np.array_equal(fold_meta["y"].astype(np.uint8), y_oof):
        raise RuntimeError("baseline OOF labels mismatch")
    token_lookup = {k: i for i, k in enumerate(occurrence_keys(ids))}
    oof_rows = np.asarray([token_lookup[k] for k in occurrence_keys(oof_ids)], dtype=np.int64)
    if not np.array_equal(y[oof_rows], y_oof):
        raise RuntimeError("token labels do not align with baseline OOF rows")
    pairwise_ranks = []
    for path in PAIR_FILES:
        source = np.load(path, allow_pickle=False)
        raw = source["erm_color_oof"].astype(np.float64)
        rank = np.empty_like(raw)
        for fold in (0, 1, 2):
            mask = folds == fold
            rank[mask] = rank01(raw[mask])
        pairwise_ranks.append(rank)
    pair_rank = np.mean(pairwise_ranks, axis=0)
    baseline_pairwise = 0.743 * base["incumbent_rank"].astype(np.float64) + 0.257 * pair_rank

    comparisons = []
    for row in group_rows:
        group = row["group"]
        test = np.flatnonzero(groups[oof_rows] == group)
        if not len(test):
            continue
        q = max(1, round(len(test) * RATE))
        yy = y_oof[test]
        residual = all_scores[oof_rows[test]].astype(np.float64)
        base_score = baseline_pairwise[test]
        residual_rank = rank01(residual)
        base_rank = rank01(base_score)
        blend = (1 - BLEND) * base_rank + BLEND * residual_rank
        metrics = {}
        for name, score in (("pairwise", base_score), ("spatial_residual", residual),
                            ("pairwise_plus_5pct_residual", blend)):
            order = np.argsort(-score, kind="stable")
            metrics[name] = {"ap": ap(yy, score), "tp_at_group_quota": int(yy[order[:q]].sum())}
        comparisons.append({"group": group, "n": int(len(test)), "positives": int(yy.sum()),
                            "group_quota": q, "metrics": metrics})

    positives = [r for r in comparisons if r["positives"]]
    output = {
        "method": "AnyThermal DINOv2-B/14 spatial patch-token PCA residual; fit normal-only 32-component subspace leaving out each of 12 source groups; panel score is mean of top-4 patch residuals",
        "features": str(TOKEN_FILE),
        "settings": {"components": N_COMPONENTS, "normal_panels_max": MAX_NORMAL_PANELS,
                     "random_patch_tokens_per_normal_panel": TOKENS_PER_PANEL,
                     "top_patch_aggregation": TOP_PATCHES, "fixed_group_blend": BLEND},
        "all_group_results": group_rows,
        "positive_group_oof_comparison": positives,
        "overfit_controls": [
            "whole acquisition group excluded from the subspace fit",
            "known positive panels excluded from every normal subspace",
            "one fixed component count and one fixed 5% blend; no leaderboard selection",
            "all eight negative-only groups reported as tail diagnostics",
        ],
        "limitations": [
            "uses global PCA over sampled spatial patch tokens rather than location-specific subspaces",
            "OOF competition comparison is group-local because independent group fits have different score scales",
            "does not replace the supervised classifier and is not a leaderboard result",
        ],
    }
    OUT_JSON.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(OUT_NPZ, ids=ids, y=y, groups=groups,
                        spatial_residual_oof=all_scores,
                        baseline_oof_rows=oof_rows,
                        baseline_pairwise_rank=baseline_pairwise.astype(np.float32))
    print(json.dumps({"positive_group_comparison": positives, "saved": str(OUT_JSON)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
