"""Sweep candidate-pool size while retaining the protected core and fixed quota."""
import json
from pathlib import Path

import numpy as np

from eval_pv_group_crossfit_stack_oof import load_features, average_precision


ROOT = Path(__import__("codex_paths").CODEX)
RESULTS = ROOT / "results"
RATE = 900 / 16377
CORE_SHARE = 790 / 900


def select(y, guard, score, fold_ids, pool_target):
    quota = round(len(y) * RATE)
    core = round(quota * CORE_SHARE)
    pool = min(len(y), max(core, round(len(y) * pool_target / 16377)))
    order = np.argsort(-guard, kind="stable")
    core_idx = order[:core]
    avail = order[core:pool]
    selected = np.r_[core_idx, avail[np.argsort(-score[avail], kind="stable")[:quota-core]]]
    return {
        "pool_rows": int(pool), "tp": int(y[selected].sum()), "quota": int(quota),
        "fold_tp": [int(y[selected[fold_ids[selected] == f]].sum()) for f in range(3)],
        "fold_ap": [average_precision(y[fold_ids == f], score[fold_ids == f]) for f in range(3)],
        "swaps_vs_guard_top_quota": int(len(np.setdiff1d(selected, order[:quota]))),
    }


def main():
    y, folds, X, names, guard, incumbent, peer_context = load_features()
    pair_data = np.load(RESULTS / "pv_pairwise_seed_stability_C0.3.npz", allow_pickle=False)
    pair = pair_data["ensemble"].astype(np.float64)
    pair_mix = 0.75*peer_context + 0.25*pair
    scores = {"incumbent": incumbent, "peer_context": peer_context, "peer_context_pairwise25": pair_mix}
    result = {name: {str(pool): select(y, guard, score, folds, pool) for pool in (1000, 1200, 1400, 1600, 1800, 2000, 2400, 3000, 4000, 6000)}
              for name, score in scores.items()}
    output = {
        "method": "fixed global hotspot quota and protected-core ratio; vary the guard-ranked candidate-pool depth",
        "n": int(len(y)), "positives": int(y.sum()), "protected_core_share": CORE_SHARE,
        "results": result,
        "limitations": "pool depth is selected with only three positive-containing OOF groups; all larger-pool gains remain a proxy and may overfit; leaderboard is decisive",
    }
    path = RESULTS / "pv_candidate_pool_sweep_oof.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
