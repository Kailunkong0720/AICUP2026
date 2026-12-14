"""Sweep blend weights and partial-swap budgets on group-held-out OOF scores."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__import__("codex_paths").CODEX)
RESULTS = ROOT / "results"
FOLD_FILES = {
    47: "pv_nested_group_pairwise_full_oof_scores.npz",
    48: "pv_nested_group_pairwise_full_oof_seed48_scores.npz",
    49: "pv_nested_group_pairwise_full_oof_seed49_scores.npz",
    51: "pv_nested_group_pairwise_ckptbce_seed51_scores.npz",
}
ALPHAS = (0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 0.275, 0.30)
SWAP_COUNTS = tuple(range(0, 61))
RATE = 900 / 16377
CORE_SHARE = 790 / 900
POOL_SHARE = 1400 / 16377


def select(y, folds, guard, score):
    quota = round(len(y) * RATE)
    core = round(quota * CORE_SHARE)
    pool = min(len(y), max(core, round(len(y) * POOL_SHARE)))
    order = np.argsort(-guard, kind="stable")
    core_idx = order[:core]
    available = order[core:pool]
    selected = np.r_[core_idx,
                     available[np.argsort(-score[available], kind="stable")[:quota-core]]]
    return selected


def describe(y, folds, selected):
    return {
        "tp": int(y[selected].sum()),
        "fold_tp": [int(y[selected[folds[selected] == f]].sum()) for f in range(3)],
    }


def main():
    base = np.load(RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz",
                   allow_pickle=False)
    fold_meta = np.load(RESULTS / "pv_size_conditional_rank_oof_features.npz",
                        allow_pickle=False)
    y = base["y"].astype(np.uint8)
    folds = fold_meta["fold_ids"].astype(np.uint8)
    guard = base["claude_rank"].astype(np.float64)
    incumbent = base["incumbent_rank"].astype(np.float64)
    ranks = {}
    for seed, filename in FOLD_FILES.items():
        source = np.load(RESULTS / filename, allow_pickle=False)
        if not np.array_equal(y, source["y"].astype(np.uint8)):
            raise RuntimeError(f"label order mismatch in {filename}")
        if not np.array_equal(folds, source["fold_ids"].astype(np.uint8)):
            raise RuntimeError(f"fold order mismatch in {filename}")
        raw = source["erm_color_oof"].astype(np.float64)
        rank = np.empty_like(raw)
        for fold in range(3):
            mask = folds == fold
            rank[mask] = (rankdata(raw[mask], method="average") - 1) / max(mask.sum() - 1, 1)
        ranks[seed] = rank

    models = {
        "ensemble_47_48_49": np.mean([ranks[s] for s in (47, 48, 49)], axis=0),
        "ensemble_47_48_49_51": np.mean([ranks[s] for s in (47, 48, 49, 51)], axis=0),
        "seed51": ranks[51],
    }
    baseline_selected = select(y, folds, guard, incumbent)
    baseline = describe(y, folds, baseline_selected)
    results = {}
    for model_name, model_rank in models.items():
        results[model_name] = {}
        for alpha in ALPHAS:
            score = (1 - alpha) * incumbent + alpha * model_rank
            full_selected = select(y, folds, guard, score)
            additions = np.setdiff1d(full_selected, baseline_selected, assume_unique=False)
            removals = np.setdiff1d(baseline_selected, full_selected, assume_unique=False)
            if len(additions) != len(removals):
                raise RuntimeError("partial swap candidate did not preserve the quota")
            add_order = additions[np.argsort(-score[additions], kind="stable")]
            remove_order = removals[np.argsort(score[removals], kind="stable")]
            curve = {}
            for count in SWAP_COUNTS:
                if count > len(additions):
                    break
                selected = np.r_[np.setdiff1d(baseline_selected, remove_order[:count],
                                              assume_unique=False), add_order[:count]]
                curve[str(count)] = describe(y, folds, selected)
            best_count = max(curve, key=lambda k: curve[k]["tp"])
            results[model_name][str(alpha)] = {
                "available_full_swaps": int(len(additions)),
                "best_oof_swap_count": int(best_count),
                "best": curve[best_count],
                "checkpoints": {k: curve[k] for k in ("10", "15", "17", "20", "25", "30", "40", "50", "60")
                                if k in curve},
                "curve": curve,
            }

    output = {
        "method": "for each alpha, rank pairwise OOF within held-out acquisition groups; select fixed quota with protected core; retain only the strongest k additions and weakest k removals relative to incumbent",
        "n": int(len(y)),
        "positives": int(y.sum()),
        "quota": round(len(y) * RATE),
        "baseline_incumbent": baseline,
        "alphas": list(ALPHAS),
        "results": results,
        "limitations": "Three held-out groups and OOF model seeds are a screening proxy; actual leaderboard score determines the winning setting.",
    }
    path = RESULTS / "pv_pairwise_bceckpt_partial_swap_sweep_oof.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({
        "baseline": baseline,
        "summary": {m: {a: {"best_k": v["best_oof_swap_count"], "best": v["best"],
                             "k17": v["checkpoints"].get("17"), "k20": v["checkpoints"].get("20")}
                        for a, v in grid.items()} for m, grid in results.items()},
        "output": str(path),
    }, indent=2))


if __name__ == "__main__":
    main()
