from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__import__("codex_paths").CODEX)
RESULTS = ROOT / "results"
RATE = 900 / 16377
PROTECT_SHARE = 790 / 900
POOL_SHARE = 1400 / 16377


def rank01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.argsort(np.argsort(values, kind="stable"), kind="stable") / max(len(values) - 1, 1)


def protected_quota(y: np.ndarray, baseline: np.ndarray, candidate: np.ndarray, alpha: float) -> dict:
    k = max(1, round(len(y) * RATE))
    core = min(k, round(k * PROTECT_SHARE))
    pool = max(core, min(len(y), round(len(y) * POOL_SHARE)))
    order = np.argsort(-baseline, kind="stable")
    available = order[core:pool]
    extra = k - core
    combo = (1 - alpha) * baseline + alpha * candidate
    selected = np.r_[order[:core], available[np.argsort(-combo[available], kind="stable")[:extra]]]
    tp = int(y[selected].sum())
    return {"tp": tp, "quota": k, "f1": float(2 * tp / (k + y.sum()))}


def main() -> None:
    baseline = np.load(RESULTS / "pv_palette_context_dg_quota_oof_ranks.npz", allow_pickle=False)
    y = baseline["y"].astype(np.uint8)
    b = baseline["claude_rank"].astype(np.float64)
    old = baseline["context_rank"].astype(np.float64)
    folds = []
    for fold in ("0", "1", "2"):
        z = np.load(RESULTS / f"pv_palette_context_gga_f{fold}_s23_oof_scores.npz", allow_pickle=False)
        folds.append((z["y"].astype(np.uint8), z["ids"].astype(str), rank01(z["context_score"])))
    gga = np.concatenate([row[2] for row in folds])
    y_gga = np.concatenate([row[0] for row in folds])
    if not np.array_equal(y, y_gga):
        raise RuntimeError("GGA OOF labels/order do not match the baseline pooled folds")
    alphas = (0.1, 0.25, 0.5, 0.75, 1.0)
    summary = {
        "method": "GGA-L paired-domain gradient-noise candidate ranked within each held-out fold",
        "validation": "group-held-out pseudo-color OOF; pooled global fixed-quota simulation, protect 790/900 and reorder within pool 1400/16377",
        "n": int(len(y)),
        "positives": int(y.sum()),
        "baseline_context_blend_50pct": protected_quota(y, b, old, 0.5),
        "baseline_context_alone": protected_quota(y, b, old, 1.0),
        "gga_blends": {str(a): protected_quota(y, b, gga, a) for a in alphas},
        "folds": [
            {
                "fold": str(i),
                "n": len(row[0]),
                "positives": int(row[0].sum()),
                "pseudo_color_ap": float(json.loads((RESULTS / "pv_palette_context_gga_cv.json").read_text(encoding="utf-8"))["folds"][i]["pseudo_color"]["ap"]),
            }
            for i, row in enumerate(folds)
        ],
        "limitation": "OOD pseudo-color OOF is a proxy; only the competition leaderboard can confirm a submission score.",
    }
    out = RESULTS / "pv_palette_context_gga_quota_evaluation.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS / "pv_palette_context_gga_quota_oof_ranks.npz", y=y, claude_rank=b, context_rank=old, gga_rank=gga)
    print(json.dumps({"saved": str(out), "baseline_context_blend_50pct": summary["baseline_context_blend_50pct"], "gga_blends": summary["gga_blends"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
