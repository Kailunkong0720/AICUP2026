"""Cross-fit a within-image pairwise ranker over existing OOF panel scores."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from eval_pv_group_crossfit_stack_oof import load_features, quota_metrics, rank01


ROOT = Path(__import__("codex_paths").CODEX)
RESULTS = ROOT / "results"


def make_pairs(X, y, folds, image_ids, train_mask, hard_score, seed, hard_n, random_n):
    rng = np.random.default_rng(seed)
    diff_rows, labels, weights = [], [], []
    images = np.unique(image_ids[train_mask])
    used_images = 0
    for image in images:
        im = train_mask & (image_ids == image)
        pos = np.flatnonzero(im & (y == 1))
        neg = np.flatnonzero(im & (y == 0))
        if not len(pos) or not len(neg):
            continue
        order = neg[np.argsort(-hard_score[neg], kind="stable")]
        n_hard = min(len(order), hard_n)
        hard = order[:n_hard]
        pool = order[n_hard:]
        n_rand = min(len(pool), random_n)
        random = rng.choice(pool, size=n_rand, replace=False) if n_rand else np.empty(0, dtype=int)
        selected_neg = np.unique(np.r_[hard, random])
        if not len(selected_neg):
            continue
        group_diffs = np.concatenate([X[p:p+1] - X[selected_neg] for p in pos], axis=0)
        # Mirrored pairs make the pairwise binary objective symmetric.
        diff_rows.extend([group_diffs, -group_diffs])
        labels.extend([np.ones(len(group_diffs), dtype=np.uint8), np.zeros(len(group_diffs), dtype=np.uint8)])
        w = np.full(2*len(group_diffs), 1.0 / (2*len(group_diffs)), dtype=np.float64)
        weights.append(w)
        used_images += 1
    if not diff_rows:
        raise RuntimeError("no within-image positive/negative pairs created")
    pair_X = np.concatenate(diff_rows, axis=0)
    pair_y = np.concatenate(labels, axis=0)
    pair_w = np.concatenate(weights, axis=0)
    return pair_X, pair_y, pair_w, used_images


def main():
    y, folds, X_all, names, guard, incumbent, peer_context = load_features()
    ids = np.load(RESULTS / "pv_size_conditional_rank_oof_features.npz", allow_pickle=False)["ids"].astype(str)
    if len(ids) != len(y):
        raise RuntimeError("image ids and score feature rows mismatch")
    base_names = ["incumbent", "context", "peer_residual", "peer_robust_z", "peer_percentile", "thermal_peak", "bright_neutral", "size"]
    base_ix = [names.index(n) for n in base_names]
    variants = {"core8": X_all[:, base_ix], "all20": X_all}
    outputs, diagnostics = {}, {}
    for variant_name, X in variants.items():
        for hard_n, random_n in ((16, 16), (32, 16)):
            for C in (0.03, 0.3, 3.0):
                name = f"pair_{variant_name}_hard{hard_n}_rand{random_n}_C{C:g}"
                score = np.zeros(len(y), dtype=np.float64)
                folds_info = []
                for f in range(3):
                    train = folds != f
                    valid = folds == f
                    pair_X, pair_y, pair_w, used_images = make_pairs(
                        X, y, folds, ids, train, peer_context, 101 + 100*f, hard_n, random_n)
                    model = LogisticRegression(C=C, max_iter=300, fit_intercept=False)
                    model.fit(pair_X, pair_y, sample_weight=pair_w)
                    pred = X[valid] @ model.coef_.reshape(-1)
                    score[valid] = rank01(pred)
                    fold_ap = average_precision(y[valid], score[valid])
                    folds_info.append({"fold": f, "pair_count": int(len(pair_y)), "training_images_with_pairs": int(used_images), "ap": fold_ap})
                    del model
                outputs[name] = score
                diagnostics[name] = {"features": base_names if variant_name == "core8" else names, "folds": folds_info}
                print(json.dumps({"model": name, "ap": [d["ap"] for d in folds_info]}, ensure_ascii=False), flush=True)

    candidate_scores = {"incumbent": incumbent, "peer_context": peer_context}
    for name, pair_rank in outputs.items():
        for alpha in (0.10, 0.25, 0.50, 0.75, 1.00):
            candidate_scores[f"{name}_blend{alpha:.2f}"] = (1-alpha)*peer_context + alpha*pair_rank
    rows = {name: quota_metrics(y, guard, score, folds) for name, score in candidate_scores.items()}
    ordered = sorted(rows.items(), key=lambda kv: (kv[1]["tp"], min(kv[1]["fold_tp"])), reverse=True)
    outdata = {
        "method": "group cross-fitted pairwise logistic ranker trained on positive-vs-negative panels from the same training image; hard and random negatives are balanced per image",
        "n": int(len(y)), "positives": int(y.sum()), "feature_names": names,
        "pairwise_core_features": base_names,
        "baseline_incumbent": rows["incumbent"], "peer_context_reference": rows["peer_context"],
        "top_candidates": [{"name": n, **r} for n, r in ordered[:25]],
        "all_quota_metrics": rows, "model_diagnostics": diagnostics,
        "limitations": "only three positive-containing groups; base OOF checkpoints have prior outer-fold model-selection caveat; ranker is exploratory and not leaderboard evidence",
    }
    out = RESULTS / "pv_pairwise_group_ranker_oof.json"
    out.write_text(json.dumps(outdata, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS / "pv_pairwise_group_ranker_oof_scores.npz", y=y, fold_ids=folds, **outputs)
    print(json.dumps({"baseline": rows["incumbent"], "peer_context": rows["peer_context"], "top_candidates": outdata["top_candidates"][:12], "saved": str(out)}, ensure_ascii=False, indent=2), flush=True)


def average_precision(y, s):
    y = np.asarray(y, dtype=np.uint8)
    if not y.sum():
        return None
    order = np.argsort(-s, kind="stable")
    yy = y[order]
    return float((np.cumsum(yy) / np.arange(1, len(yy)+1) * yy).sum() / yy.sum())


if __name__ == "__main__":
    main()
