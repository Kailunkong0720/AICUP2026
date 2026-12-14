"""Cross-fit a small score stacker across source folds to test transfer."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__import__("codex_paths").CODEX)
RESULTS = ROOT / "results"
RATE = 900 / 16377
CORE_SHARE = 790 / 900
POOL_SHARE = 1400 / 16377


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return np.full(len(x), 0.5)
    return (rankdata(x, method="average") - 1) / (len(x) - 1)


def rank_by_fold(x, folds):
    out = np.empty(len(x), dtype=np.float64)
    for f in range(3):
        m = folds == f
        out[m] = rank01(x[m])
    return out


def quota_metrics(y, guard, score, folds):
    quota = round(len(y) * RATE)
    core = round(quota * CORE_SHARE)
    pool = min(len(y), max(core, round(len(y) * POOL_SHARE)))
    order = np.argsort(-guard, kind="stable")
    available = order[core:pool]
    selected = np.r_[order[:core], available[np.argsort(-score[available], kind="stable")[:quota-core]]]
    return {
        "tp": int(y[selected].sum()), "quota": int(quota),
        "fold_tp": [int(y[selected[folds[selected] == f]].sum()) for f in range(3)],
        "fold_ap": [average_precision(y[folds == f], score[folds == f]) for f in range(3)],
    }


def average_precision(y, s):
    y = np.asarray(y, dtype=np.uint8)
    if y.sum() == 0:
        return None
    order = np.argsort(-s, kind="stable")
    yy = y[order]
    return float((np.cumsum(yy) / np.arange(1, len(yy)+1) * yy).sum() / yy.sum())


def group_weights(y, folds, train_mask, mode):
    weights = np.zeros(len(y), dtype=np.float64)
    train_folds = sorted(np.unique(folds[train_mask]).tolist())
    for f in train_folds:
        fm = train_mask & (folds == f)
        if mode == "group_equal":
            weights[fm] = 1.0 / max(fm.sum(), 1)
        else:
            for cls in (0, 1):
                cm = fm & (y == cls)
                weights[cm] = 0.5 / max(cm.sum(), 1)
    return weights[train_mask]


def load_features():
    base = np.load(RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz", allow_pickle=False)
    peer = np.load(RESULTS / "pv_thermal_peer_oof_ranks.npz", allow_pickle=False)
    colors = np.load(RESULTS / "pv_palette_color_cues_oof_ranks.npz", allow_pickle=False)
    multi = np.load(RESULTS / "pv_multiscale_local_hotspot_oof_ranks.npz", allow_pickle=False)
    frequency = np.load(RESULTS / "pv_frequency_dg_oof_scores.npz", allow_pickle=False)
    unip = np.load(RESULTS / "unip_frozen_oof_scores_v1.npz", allow_pickle=False)
    wb = np.load(RESULTS / "pv_palette_context_whitebalance_oof_scores.npz", allow_pickle=False)
    flip = np.load(RESULTS / "pv_palette_context_flip_tta_oof_ranks.npz", allow_pickle=False)
    size = np.load(RESULTS / "pv_size_conditional_rank_oof_features.npz", allow_pickle=False)
    y = base["y"].astype(np.uint8)
    folds = multi["fold_ids"].astype(np.uint8)
    for name, z in (("peer", peer), ("colors", colors), ("frequency", frequency), ("unip", unip), ("wb", wb), ("flip", flip), ("size", size)):
        if len(z[z.files[0]]) != len(y):
            raise RuntimeError(f"{name} rows mismatch")
    for name, z in (("peer", peer), ("colors", colors), ("frequency", frequency), ("unip", unip), ("wb", wb), ("size", size)):
        if "y" in z.files and not np.array_equal(y, z["y"].astype(np.uint8)):
            raise RuntimeError(f"{name} labels/order mismatch")

    raw = {
        "claude": base["claude_rank"],
        "incumbent": base["incumbent_rank"],
        "context": base["context_rank"],
        "peer_residual": peer["neighbor_residual"],
        "peer_robust_z": peer["neighbor_robust_z"],
        "peer_percentile": peer["neighbor_percentile"],
        "thermal_peak": peer["hot_peak"],
        "bright_neutral": colors["bright_neutral_fraction"],
        "red_fraction": colors["red_fraction"],
        "red_orange": colors["red_orange_fraction"],
        "yellow": colors["yellow_fraction"],
        "warm_blob": colors["warm_blob_fraction"],
        "red_excess": colors["red_channel_excess_q99"],
        "multiscale": multi["cue_rank"],
        "frequency": frequency["frequency"],
        "unip": unip["unip_rank"],
        "grayworld": wb["grayworld_rank"],
        "whitepatch": wb["whitepatch_rank"],
        "flip_mean": np.mean(np.column_stack([flip[k] for k in ("hflip_rank", "vflip_rank", "hvflip_rank")]), axis=1),
        "size": np.log1p(size["short_side"]),
    }
    names = list(raw)
    X = np.column_stack([rank_by_fold(np.asarray(raw[n], dtype=np.float64), folds) for n in names])
    guard = base["claude_rank"].astype(np.float64)
    incumbent = base["incumbent_rank"].astype(np.float64)
    context = base["context_rank"].astype(np.float64)
    peer_rank = rank_by_fold(peer["neighbor_residual"], folds)
    peer_blend = 0.85*incumbent + 0.10*context + 0.05*peer_rank
    return y, folds, X, names, guard, incumbent, peer_blend


def main():
    y, folds, X, feature_names, guard, incumbent, peer_blend = load_features()
    predictions = {}
    diagnostics = {}
    model_builders = {
        "logreg_group_equal_c0.03": (lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=400)), "group_equal"),
        "logreg_group_equal_c0.3": (lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=400)), "group_equal"),
        "logreg_class_equal_c0.03": (lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=400)), "group_class_equal"),
        "logreg_class_equal_c0.3": (lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=400)), "group_class_equal"),
        "histgb_group_equal": (lambda: HistGradientBoostingClassifier(max_iter=100, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=120, l2_regularization=5), "group_equal"),
        "histgb_class_equal": (lambda: HistGradientBoostingClassifier(max_iter=100, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=120, l2_regularization=5), "group_class_equal"),
        "extratrees_group_equal": (lambda: ExtraTreesClassifier(n_estimators=250, min_samples_leaf=30, max_features=0.8, n_jobs=-1, random_state=20261025), "group_equal"),
        "extratrees_class_equal": (lambda: ExtraTreesClassifier(n_estimators=250, min_samples_leaf=30, max_features=0.8, n_jobs=-1, random_state=20261025), "group_class_equal"),
    }
    for name, (builder, weight_mode) in model_builders.items():
        score = np.zeros(len(y), dtype=np.float64)
        fold_info = []
        for f in range(3):
            train = folds != f
            valid = folds == f
            model = builder()
            weights = group_weights(y, folds, train, weight_mode)
            fit_kwargs = {"logisticregression__sample_weight": weights} if name.startswith("logreg") else {"sample_weight": weights}
            model.fit(X[train], y[train], **fit_kwargs)
            if hasattr(model, "predict_proba"):
                pred = model.predict_proba(X[valid])[:, 1]
            else:
                pred = model.decision_function(X[valid])
            score[valid] = rank01(pred)
            fold_info.append({"fold": f, "train_n": int(train.sum()), "valid_n": int(valid.sum()), "valid_positive": int(y[valid].sum()), "ap": average_precision(y[valid], score[valid])})
            del model
        predictions[name] = score
        diagnostics[name] = {"folds": fold_info}
        print(json.dumps({"model": name, "ap": [d["ap"] for d in fold_info]}, ensure_ascii=False), flush=True)

    candidate_scores = {"incumbent": incumbent, "peer_context": peer_blend, **predictions}
    rows = {name: quota_metrics(y, guard, score, folds) for name, score in candidate_scores.items()}
    ordered = sorted(rows.items(), key=lambda kv: (kv[1]["tp"], min(kv[1]["fold_tp"])), reverse=True)
    output = {
        "method": "cross-fitted tabular stacking: fit on two held-out source folds, predict the third; stack inputs are fold-normalized OOF model and image/thermal cue ranks",
        "n": int(len(y)), "positives": int(y.sum()),
        "features": feature_names,
        "baseline_incumbent": rows["incumbent"],
        "peer_context_reference": rows["peer_context"],
        "top_candidates": [{"name": name, **metric} for name, metric in ordered],
        "all_quota_metrics": rows,
        "model_diagnostics": diagnostics,
        "limitations": "only three positive-containing folds; base model OOF checkpoints were selected using outer fold in earlier work; group-CV meta scores are exploratory and not leaderboard evidence",
    }
    out = RESULTS / "pv_group_crossfit_stack_oof.json"
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS / "pv_group_crossfit_stack_oof_scores.npz", y=y, fold_ids=folds, **predictions)
    print(json.dumps({"baseline": rows["incumbent"], "peer_context": rows["peer_context"], "top_candidates": output["top_candidates"][:12], "saved": str(out)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
