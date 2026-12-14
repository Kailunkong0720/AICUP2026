"""Sweep protected candidate-pool depth at the validated 20% blend."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__import__("codex_paths").CODEX)
RESULTS = ROOT / "results"
SEED_FILES = {
    47: "pv_nested_group_pairwise_full_oof_scores.npz",
    48: "pv_nested_group_pairwise_full_oof_seed48_scores.npz",
    49: "pv_nested_group_pairwise_full_oof_seed49_scores.npz",
    51: "pv_nested_group_pairwise_ckptbce_seed51_scores.npz",
}
POOL_TARGETS = (1000, 1200, 1400, 1600, 1800, 2000, 2400, 3000)
CHECK_K = (0, 10, 17, 20, 25, 30, 33, 40, 45, 50, 55, 59)
ALPHA = 0.20
RATE = 900 / 16377
CORE_SHARE = 790 / 900


def select(y, guard, score, pool_target):
    quota = round(len(y) * RATE)
    core = round(quota * CORE_SHARE)
    pool = min(len(y), max(core, round(len(y) * pool_target / 16377)))
    order = np.argsort(-guard, kind="stable")
    available = order[core:pool]
    selected = np.r_[order[:core],
                     available[np.argsort(-score[available], kind="stable")[:quota-core]]]
    return selected, pool


def metrics(y, folds, selected):
    return {"tp": int(y[selected].sum()),
            "fold_tp": [int(y[selected[folds[selected] == f]].sum()) for f in range(3)]}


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
    for seed, filename in SEED_FILES.items():
        source = np.load(RESULTS / filename, allow_pickle=False)
        if not np.array_equal(y, source["y"].astype(np.uint8)):
            raise RuntimeError(f"label mismatch: {filename}")
        if not np.array_equal(folds, source["fold_ids"].astype(np.uint8)):
            raise RuntimeError(f"fold mismatch: {filename}")
        raw = source["erm_color_oof"].astype(np.float64)
        rank = np.empty_like(raw)
        for fold in range(3):
            mask = folds == fold
            rank[mask] = (rankdata(raw[mask], method="average") - 1) / max(mask.sum() - 1, 1)
        ranks[seed] = rank
    models = {
        "ensemble_47_48_49": np.mean([ranks[s] for s in (47, 48, 49)], axis=0),
        "ensemble_47_48_49_51": np.mean([ranks[s] for s in (47, 48, 49, 51)], axis=0),
    }
    results = {}
    for name, model_rank in models.items():
        results[name] = {}
        blended = (1 - ALPHA) * incumbent + ALPHA * model_rank
        for pool_target in POOL_TARGETS:
            base_selected, pool_rows = select(y, guard, incumbent, pool_target)
            full_selected, _ = select(y, guard, blended, pool_target)
            additions = np.setdiff1d(full_selected, base_selected)
            removals = np.setdiff1d(base_selected, full_selected)
            if len(additions) != len(removals):
                raise RuntimeError("pool change does not preserve the fixed quota")
            add_order = additions[np.argsort(-blended[additions], kind="stable")]
            remove_order = removals[np.argsort(blended[removals], kind="stable")]
            curve = {}
            for k in CHECK_K:
                if k > len(additions):
                    continue
                chosen = np.r_[np.setdiff1d(base_selected, remove_order[:k]), add_order[:k]]
                curve[str(k)] = metrics(y, folds, chosen)
            best_k = max(curve, key=lambda k: curve[k]["tp"])
            results[name][str(pool_target)] = {
                "pool_rows": int(pool_rows),
                "full_supported_swaps": int(len(additions)),
                "best_checked_k": int(best_k),
                "best_checked": curve[best_k],
                "k17": curve.get("17"),
                "k33": curve.get("33"),
                "k55": curve.get("55"),
                "curve": curve,
            }
    output = {
        "method": "20% pairwise rank blend, fixed 790/900 protected core; sweep candidate-pool depth and partial-swap budget against incumbent OOF selection",
        "n": int(len(y)),
        "positives": int(y.sum()),
        "quota": round(len(y) * RATE),
        "alpha": ALPHA,
        "pool_targets": list(POOL_TARGETS),
        "results": results,
        "limitation": "Three held-out acquisition groups; all OOF results screen settings and do not guarantee leaderboard gains.",
    }
    path = RESULTS / "pv_pairwise_bceckpt_pool_oof.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"results": {m: {p: {"pool_rows": v["pool_rows"],
                                                "swaps": v["full_supported_swaps"],
                                                "best_k": v["best_checked_k"],
                                                "best": v["best_checked"],
                                                "k17": v["k17"]}
                                     for p, v in grid.items()} for m, grid in results.items()},
                     "output": str(path)}, indent=2))


if __name__ == "__main__":
    main()
