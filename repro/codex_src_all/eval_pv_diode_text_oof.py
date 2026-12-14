"""Group-held-out check of the PV bypass-diode thermal-shape feature.

Reads the source dataset and existing crop cache, writes only results beneath
D:\\codextaiyang. No source files are modified.
"""
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
sys.path.insert(0, str(WORK))
import hotspot_cls as H
from diode_feat import feats
from official_metric import root_cause_category


def main():
    # The cache already exists; fail closed rather than creating one in SOURCE.
    cache = WORK / "hotspot_crops.npz"
    if not cache.is_file():
        raise FileNotFoundError(f"Refusing to build a source-side cache: {cache}")
    X, y, ids = H.load_dataset()
    ids = ids.astype(str)
    cats = []
    for p in sorted(glob.glob(str(SOURCE / "9_16_train_set" / "train" / "IR" / "label" / "*.json"))):
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
        for s in doc["shapes"]:
            if len(s.get("points", [])) >= 3:
                cats.append(root_cause_category(s["label"], s.get("reason", "")) if s["label"] == "hotspot" else "")
    cats = np.asarray(cats, dtype=object)
    if len(cats) != len(y):
        raise RuntimeError(f"label alignment mismatch: {len(cats)} != {len(y)}")

    group_map = {
        r["frame_id"]: r["group"]
        for r in csv.DictReader(open(SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv", encoding="utf-8-sig"))
    }
    panel_groups = np.asarray([group_map.get(i, "?") for i in ids], dtype=object)
    hot = np.flatnonzero(y == 1)
    F = np.full((len(y), 3), np.nan, dtype=np.float32)
    for i in hot:
        F[i] = feats(X[i])
    is_diode = cats == "hot_diode"

    summary = {
        "n": int(len(y)),
        "hotspots": int(len(hot)),
        "cause_counts": dict(Counter(cats[hot])),
        "groups": {},
        "folds": {},
        "feature_columns": ["strip", "uniformity", "strip_x_uniformity"],
        "validation": "leave-one-group-fold-out; threshold is the 20th-highest feature among training hotspots; no held-out cause labels used to set threshold",
    }
    for g in sorted(set(panel_groups)):
        ix = hot[panel_groups[hot] == g]
        if not len(ix):
            continue
        vals = F[ix, 2]
        pos, neg = vals[is_diode[ix]], vals[~is_diode[ix]]
        within_auc = None
        if len(pos) and len(neg):
            # Mann-Whitney AUC with half credit for ties.
            within_auc = float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))
        summary["groups"][g] = {
            "n_hotspots": int(len(ix)),
            "n_diode": int(is_diode[ix].sum()),
            "score_quantiles_all": [float(x) for x in np.quantile(vals, [0.5, 0.9, 0.95, 0.99])],
            "score_quantiles_diode": [float(x) for x in np.quantile(vals[is_diode[ix]], [0.1, 0.25, 0.5, 0.75, 0.9])] if is_diode[ix].any() else [],
            "score_quantiles_other": [float(x) for x in np.quantile(vals[~is_diode[ix]], [0.5, 0.9, 0.95, 0.99])] if (~is_diode[ix]).any() else [],
            "within_group_diode_auc": within_auc,
        }

    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    for fold, val_ids in foldmap.items():
        val_mask = np.isin(ids, val_ids)
        tr = hot[~val_mask[hot]]
        va = hot[val_mask[hot]]
        row = {"heldout_groups": sorted(set(panel_groups[va])), "n_hotspots": int(len(va)), "n_diode": int(is_diode[va].sum())}
        if len(tr) >= 20:
            threshold = float(np.sort(F[tr, 2])[-20])
            chosen = va[F[va, 2] >= threshold]
            row.update({
                "threshold_top20_train": threshold,
                "selected_heldout": int(len(chosen)),
                "true_diode_heldout": int(is_diode[chosen].sum()),
                "precision": float(is_diode[chosen].mean()) if len(chosen) else None,
                "recall": float(is_diode[chosen].sum() / max(is_diode[va].sum(), 1)),
                "selected_by_group": {g: int(np.sum((panel_groups[chosen] == g))) for g in sorted(set(panel_groups[chosen]))},
            })
        summary["folds"][fold] = row

    out = ROOT / "results" / "pv_diode_text_oof_feature.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
