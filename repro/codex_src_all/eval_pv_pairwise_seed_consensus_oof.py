"""Screen one fixed seed-consensus penalty on the incumbent group-OOF policy."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score


ROOT = Path(__import__("codex_paths").CODEX)
RESULTS = ROOT / "results"
BASE = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
FOLD_META = RESULTS / "pv_size_conditional_rank_oof_features.npz"
PAIR_FILES = {
    47: RESULTS / "pv_nested_group_pairwise_full_oof_scores.npz",
    48: RESULTS / "pv_nested_group_pairwise_full_oof_seed48_scores.npz",
    49: RESULTS / "pv_nested_group_pairwise_full_oof_seed49_scores.npz",
    51: RESULTS / "pv_nested_group_pairwise_ckptbce_seed51_scores.npz",
}
OUT_JSON = RESULTS / "pv_pairwise_seed_consensus_oof.json"
OUT_NPZ = RESULTS / "pv_pairwise_seed_consensus_oof_scores.npz"

ALPHA = 0.257
LAMBDA = 0.25
KEEP_SWAPS = 17
QUOTA_SHARE = 900 / 16377
POOL_SHARE = 1400 / 16377
PROTECTED_SHARE = 790 / 900


def rank01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return np.full(len(values), 0.5)
    return (rankdata(values, method="average") - 1) / (len(values) - 1)


def policy_selection(y: np.ndarray, guard: np.ndarray, incumbent: np.ndarray,
                     pair_rank: np.ndarray) -> tuple[np.ndarray, dict]:
    n = len(y)
    quota = round(n * QUOTA_SHARE)
    core = min(quota, round(quota * PROTECTED_SHARE))
    pool = max(core, min(n, round(n * POOL_SHARE)))
    guard_order = np.argsort(-guard, kind="stable")
    protected = guard_order[:core]
    available = guard_order[core:pool]
    base = np.r_[protected,
                 available[np.argsort(-incumbent[available], kind="stable")[:quota-core]]]

    combined = (1 - ALPHA) * incumbent + ALPHA * pair_rank
    full = np.r_[protected,
                 available[np.argsort(-combined[available], kind="stable")[:quota-core]]]
    additions = np.setdiff1d(full, base)
    removals = np.setdiff1d(base, full)
    if len(additions) != len(removals):
        raise RuntimeError("candidate additions/removals differ")
    additions = additions[np.argsort(-combined[additions], kind="stable")]
    removals = removals[np.argsort(combined[removals], kind="stable")]
    k = min(KEEP_SWAPS, len(additions))
    selected = np.r_[np.setdiff1d(base, removals[:k]), additions[:k]]
    return selected, {
        "quota": int(quota),
        "protected_core": int(core),
        "pool": int(pool),
        "candidate_swap_opportunities": int(len(additions)),
        "applied_partial_swaps": int(k),
    }


def summarize(y: np.ndarray, folds: np.ndarray, selected: np.ndarray,
              pair_rank: np.ndarray) -> dict:
    return {
        "tp": int(y[selected].sum()),
        "quota": int(len(selected)),
        "fold_tp": [int(y[selected[folds[selected] == f]].sum()) for f in (0, 1, 2)],
        "fold_ap": [float(average_precision_score(y[folds == f], pair_rank[folds == f]))
                    for f in (0, 1, 2)],
    }


def main() -> None:
    base = np.load(BASE, allow_pickle=False)
    meta = np.load(FOLD_META, allow_pickle=False)
    y = base["y"].astype(np.uint8)
    folds = meta["fold_ids"].astype(np.uint8)
    if not np.array_equal(meta["y"].astype(np.uint8), y):
        raise RuntimeError("fold metadata and incumbent labels are misaligned")

    seeds = []
    scores = []
    for seed, path in PAIR_FILES.items():
        data = np.load(path, allow_pickle=False)
        if not np.array_equal(data["y"].astype(np.uint8), y):
            raise RuntimeError(f"seed {seed} labels are misaligned")
        if not np.array_equal(data["fold_ids"].astype(np.uint8), folds):
            raise RuntimeError(f"seed {seed} folds are misaligned")
        scores.append(data["erm_color_oof"].astype(np.float64))
        seeds.append(seed)

    scores_array = np.stack(scores)
    seed_ranks = np.empty_like(scores_array)
    for fold in (0, 1, 2):
        mask = folds == fold
        for seed_i in range(len(seeds)):
            seed_ranks[seed_i, mask] = rank01(scores_array[seed_i, mask])

    mean_rank = seed_ranks.mean(axis=0)
    rank_sd = seed_ranks.std(axis=0)
    penalized_rank = mean_rank - LAMBDA * rank_sd
    guard = base["claude_rank"].astype(np.float64)
    incumbent = base["incumbent_rank"].astype(np.float64)

    baseline_selected, policy = policy_selection(y, guard, incumbent, mean_rank)
    candidate_selected, _ = policy_selection(y, guard, incumbent, penalized_rank)
    output = {
        "method": "fixed mean rank minus 0.25 times across-seed rank standard deviation",
        "seeds": seeds,
        "lambda": LAMBDA,
        "blend": {"incumbent_rank": 1 - ALPHA, "pairwise_consensus_rank": ALPHA},
        "policy": policy,
        "baseline_mean_seed_rank": summarize(y, folds, baseline_selected, mean_rank),
        "candidate_seed_consensus_rank": summarize(y, folds, candidate_selected, penalized_rank),
        "rank_sd_summary": {
            "mean": float(rank_sd.mean()),
            "p95": float(np.quantile(rank_sd, 0.95)),
        },
        "limitations": (
            "OOF covers only three positive-bearing held-out folds and follows extensive prior "
            "candidate search; equal quota hits and small AP changes are screening evidence only."
        ),
    }
    OUT_JSON.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(OUT_NPZ, y=y, fold_ids=folds,
                        mean_seed_rank=mean_rank.astype(np.float32),
                        seed_rank_std=rank_sd.astype(np.float32),
                        consensus_rank=penalized_rank.astype(np.float32))
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
