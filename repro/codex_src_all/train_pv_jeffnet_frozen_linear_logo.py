"""Fit one strongly regularized frozen-JEFFNet linear readout with LOGO OOF.

The PVF-10 encoder and features stay frozen. Each prediction is made by a
logistic readout trained on the other 11 source groups only; scaler and class
weights are fitted inside that outer training split. No architecture/epoch
search is performed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__import__("codex_paths").CODEX)
FEATURES = ROOT / "results" / "pv_jeffnet_pvf10_group_oof_scores.npz"
OUT_JSON = ROOT / "results" / "pv_jeffnet_frozen_linear_logo.json"
OUT_NPZ = ROOT / "results" / "pv_jeffnet_frozen_linear_logo_scores.npz"
REGULARIZATION_C = 0.1
QUOTA_RATE = 900 / 16377


def metrics(y: np.ndarray, score: np.ndarray) -> dict:
    y = np.asarray(y, dtype=np.uint8)
    score = np.asarray(score, dtype=np.float64)
    positives = int(y.sum())
    if positives == 0 or positives == len(y):
        return {"rows": int(len(y)), "positives": positives, "ap": None,
                "auc": None, "quota": int(round(len(y) * QUOTA_RATE)),
                "top_quota_tp": 0}
    k = min(len(y), round(len(y) * QUOTA_RATE))
    selected = np.argsort(-score, kind="stable")[:k]
    return {
        "rows": int(len(y)), "positives": positives,
        "ap": float(average_precision_score(y, score)),
        "auc": float(roc_auc_score(y, score)),
        "quota": int(k), "top_quota_tp": int(y[selected].sum()),
    }


def main() -> None:
    d = np.load(FEATURES, allow_pickle=False)
    x = d["features"].astype(np.float32)
    y = d["y"].astype(np.uint8)
    groups = d["groups"].astype(str)
    scores = np.full(len(y), np.nan, dtype=np.float32)
    fold_details = {}

    for group in sorted(np.unique(groups)):
        train = groups != group
        test = ~train
        scaler = StandardScaler(copy=True)
        x_train = scaler.fit_transform(x[train])
        x_test = scaler.transform(x[test])
        model = LogisticRegression(
            C=REGULARIZATION_C,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=500,
            tol=1e-4,
        )
        model.fit(x_train, y[train])
        scores[test] = model.decision_function(x_test).astype(np.float32)
        fold_details[str(group)] = {
            "train_rows": int(train.sum()),
            "train_positives": int(y[train].sum()),
            "heldout": metrics(y[test], scores[test]),
            "converged_iterations": int(model.n_iter_[0]),
            "convergence_warning_possible": bool(model.n_iter_[0] >= 500),
        }
        print(json.dumps({"group": str(group), **fold_details[str(group)]}), flush=True)

    if not np.isfinite(scores).all():
        raise RuntimeError("some held-out rows did not receive a LOGO prediction")
    positive_group_details = [v["heldout"] for v in fold_details.values()
                              if v["heldout"]["positives"] > 0]
    quota_sum = sum(v["heldout"]["quota"] or 0 for v in fold_details.values())
    local_quota_tp = sum(v["heldout"]["top_quota_tp"] or 0
                         for v in fold_details.values())
    result = {
        "method": "external JEFFNet PVF-10 1024D fused feature; StandardScaler + class-balanced L2 logistic regression (C=0.1), leave-one-source-group-out across all 12 groups",
        "trainable_parameters": "linear readout only; both encoders and JEFFNet projection layers frozen",
        "regularization_C": REGULARIZATION_C,
        "quota_rate": QUOTA_RATE,
        "groupwise_equal_rate_proxy": {
            "quota": int(quota_sum),
            "top_quota_tp": int(local_quota_tp),
            "note": "Ranks are normalized by selecting a fixed 5.5% quota inside each held-out group. Because each LOGO fold uses a separately fitted model, this is not the competition's global quota and is reported only as a groupwise diagnostic.",
        },
        "positive_group_macro_ap": float(np.mean([v["ap"] for v in positive_group_details])),
        "positive_group_macro_auc": float(np.mean([v["auc"] for v in positive_group_details])),
        "group_oof": fold_details,
        "limitations": "This is a low-capacity LOGO readout, not a nested hyperparameter search. C was fixed before evaluating outer predictions. Separately trained LOGO heads can have different score scales, so pooled AP/quota are not reported as a global ranking; compare only per-group ranking metrics. The incumbent's base/guard OOF scores are missing for four source groups.",
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(OUT_NPZ, y=y, ids=d["ids"], groups=groups,
                        oof_score=scores)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
