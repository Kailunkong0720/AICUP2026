"""Check whether the group-cross-fitted pairwise ranker survives pair sampling seeds."""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from eval_pv_group_crossfit_stack_oof import load_features, quota_metrics, rank01
from eval_pv_pairwise_group_ranker_oof import make_pairs, average_precision


ROOT = Path(__import__("codex_paths").CODEX)
RESULTS = ROOT / "results"


def main():
    y, folds, X_all, names, guard, incumbent, peer_context = load_features()
    ids = np.load(RESULTS / "pv_size_conditional_rank_oof_features.npz", allow_pickle=False)["ids"].astype(str)
    ix = [names.index(n) for n in ("incumbent", "context", "peer_residual", "peer_robust_z", "peer_percentile", "thermal_peak", "bright_neutral", "size")]
    X = X_all[:, ix]
    seed_results = {}
    for C in (0.3, 3.0):
        seed_scores = []
        for seed in (11, 29, 47):
            score = np.zeros(len(y), dtype=np.float64)
            for f in range(3):
                train, valid = folds != f, folds == f
                pair_X, pair_y, pair_w, _ = make_pairs(X, y, folds, ids, train, peer_context, seed + 101*f, 16, 16)
                model = LogisticRegression(C=C, max_iter=300, fit_intercept=False)
                model.fit(pair_X, pair_y, sample_weight=pair_w)
                score[valid] = rank01(X[valid] @ model.coef_.reshape(-1))
            seed_scores.append(score)
            seed_results[f"C{C:g}_seed{seed}"] = {
                "quota": quota_metrics(y, guard, score, folds),
                "fold_ap": [average_precision(y[folds == f], score[folds == f]) for f in range(3)],
            }
        avg = np.mean(np.stack(seed_scores), axis=0)
        avg = np.concatenate([rank01(avg[folds == f]) if f in (0, 1, 2) else avg[folds == f] for f in (0, 1, 2)])
        # OOF rows are concatenated in fold order, so per-fold ranks can be concatenated directly.
        seed_results[f"C{C:g}_ensemble3"] = {
            "quota": quota_metrics(y, guard, avg, folds),
            "fold_ap": [average_precision(y[folds == f], avg[folds == f]) for f in range(3)],
        }
        for alpha in (0.10, 0.25, 0.50):
            mixed = (1-alpha)*peer_context + alpha*avg
            seed_results[f"C{C:g}_ensemble3_blend{alpha:.2f}"] = {
                "quota": quota_metrics(y, guard, mixed, folds),
                "fold_ap": [average_precision(y[folds == f], mixed[folds == f]) for f in range(3)],
            }
        np.savez_compressed(RESULTS / f"pv_pairwise_seed_stability_C{C:g}.npz", **{f"seed_{s}": z for s,z in zip((11,29,47),seed_scores)}, ensemble=avg)
    out = {
        "method": "three-seed repeated negative sampling for pairwise rankers, with group-held-out outer predictions",
        "reference_peer_context": quota_metrics(y, guard, peer_context, folds),
        "results": seed_results,
        "limitations": "only three positive-containing folds; meta features reuse base OOF ranks with prior checkpoint-selection caveat; no leaderboard score",
    }
    path = RESULTS / "pv_pairwise_seed_stability.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
