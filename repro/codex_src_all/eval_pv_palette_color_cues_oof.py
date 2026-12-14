"""Probe explicit pseudo-color/red-hot-pixel cues under the AIDEA quota.

Source annotations and pseudo-color images are read-only. Outputs stay in D:\\codextaiyang.
The experiment ranks a few predeclared HSV/channel cues and blends them at low
weights with the current incumbent OOF ranking; it does not train a model.
"""
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
LABELS = SOURCE / "9_16_train_set" / "train" / "IR" / "label"
COLOR = SOURCE / "work" / "color_val" / "IR"
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
CACHE = ROOT / "cache" / "pv_palette_color_cues_v1.npz"
RANKS = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
RATE = 900 / 16377
CORE_SHARE = 790 / 900
POOL_SHARE = 1400 / 16377

FEATURES = (
    "red_fraction",
    "red_orange_fraction",
    "yellow_fraction",
    "bright_neutral_fraction",
    "warm_blob_fraction",
    "red_channel_excess_q99",
)


def read_color(path):
    # OpenCV imread does not consistently accept non-ASCII Windows paths.
    raw = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def get_masked_pixels(image, polygon):
    points = np.asarray(polygon, dtype=np.int32)
    h, w = image.shape[:2]
    x0 = max(0, int(points[:, 0].min()))
    y0 = max(0, int(points[:, 1].min()))
    x1 = min(w, int(points[:, 0].max()) + 1)
    y1 = min(h, int(points[:, 1].max()) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = image[y0:y1, x0:x1]
    local = points.copy()
    local[:, 0] -= x0
    local[:, 1] -= y0
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [local], 1)
    # Remove polygon-edge pixels so frame/seam colors do not dominate tiny cues.
    if min(mask.shape) >= 5:
        mask = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    bgr = crop[mask > 0]
    return bgr if len(bgr) else None


def extract_rows():
    if CACHE.is_file():
        data = np.load(CACHE, allow_pickle=False)
        return data["ids"].astype(str), data["y"].astype(np.uint8), data["features"]

    ids, labels, features = [], [], []
    files = sorted(LABELS.glob("*.json"))
    for i, label_path in enumerate(files, 1):
        annotation = json.loads(label_path.read_text(encoding="utf-8"))
        image_path = COLOR / f"{label_path.stem}.jpg"
        image = read_color(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not decode pseudo-color view: {image_path}")
        rows = [shape for shape in annotation["shapes"] if len(shape.get("points", [])) >= 3]
        for shape in rows:
            bgr = get_masked_pixels(image, shape["points"])
            if bgr is None:
                raise RuntimeError(f"empty panel mask in {label_path.name}")
            hsv = cv2.cvtColor(bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
            h, s, v = hsv.T.astype(np.float32)
            red = ((h <= 10) | (h >= 170)) & (s >= 60) & (v >= 80)
            red_orange = (h <= 25) & (s >= 45) & (v >= 100)
            yellow = (h >= 16) & (h <= 36) & (s >= 60) & (v >= 120)
            bright_neutral = (v >= 245) & (s <= 140)
            warm_blob = (h <= 12) & (s >= 80) & (v >= 130)
            # R-G excess is distinct from grayscale intensity and detects the
            # red part of the pseudo-color palette without assuming all hot
            # pixels are red.
            bgr = bgr.astype(np.float32)
            red_excess = bgr[:, 2] - bgr[:, 1]
            q99 = float(np.quantile(red_excess, 0.99))
            features.append([
                float(red.mean()),
                float(red_orange.mean()),
                float(yellow.mean()),
                float(bright_neutral.mean()),
                float(warm_blob.mean()),
                q99,
            ])
            labels.append(int(shape["label"] == "hotspot"))
            ids.append(label_path.stem)
        if i % 150 == 0:
            print(f"color cue extraction {i}/{len(files)} images", flush=True)
    ids = np.asarray(ids, dtype="U16")
    labels = np.asarray(labels, dtype=np.uint8)
    features = np.asarray(features, dtype=np.float32)
    np.savez_compressed(CACHE, ids=ids, y=labels, features=features)
    return ids, labels, features


def rank01(values):
    values = np.asarray(values, dtype=np.float64)
    return np.argsort(np.argsort(values, kind="stable"), kind="stable") / max(len(values) - 1, 1)


def select(y, guard, incumbent, candidate, fold_ids):
    k = max(1, round(len(y) * RATE))
    core = min(k, round(k * CORE_SHARE))
    pool = max(core, min(len(y), round(len(y) * POOL_SHARE)))
    order = np.argsort(-guard, kind="stable")
    available = order[core:pool]
    selected = np.r_[order[:core], available[np.argsort(-candidate[available], kind="stable")[:k-core]]]
    return {
        "tp": int(y[selected].sum()), "quota": int(k),
        "fold_tp": [int(y[selected[fold_ids[selected] == f]].sum()) for f in range(3)],
        "swaps": int(len(np.setdiff1d(selected, np.argsort(-guard, kind="stable")[:k]))),
    }


def average_precision(y, score):
    order = np.argsort(-score, kind="stable")
    ranked = y[order]
    if not ranked.sum():
        return 0.0
    return float((np.cumsum(ranked) / np.arange(1, len(ranked)+1) * ranked).sum() / ranked.sum())


def main():
    ids, y, X = extract_rows()
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    data = np.load(RANKS, allow_pickle=False)
    labels = data["y"].astype(np.uint8)
    guard = data["claude_rank"].astype(np.float64)
    incumbent = data["incumbent_rank"].astype(np.float64)
    context = data["context_rank"].astype(np.float64)

    fold_rows = []
    feature_ranks = {name: [] for name in FEATURES}
    y_oof = []
    for fold_no, fold in enumerate(("0", "1", "2")):
        mask = np.isin(ids, foldmap[fold])
        fold_y = y[mask]
        y_oof.append(fold_y)
        for j, name in enumerate(FEATURES):
            feature_ranks[name].append(rank01(X[mask, j]))
        fold_rows.append(np.full(mask.sum(), fold_no, dtype=np.uint8))
    y_oof = np.concatenate(y_oof)
    fold_ids = np.concatenate(fold_rows)
    if len(y_oof) != len(labels) or not np.array_equal(y_oof, labels):
        raise RuntimeError("color-cue panel rows do not align with incumbent OOF rows")

    summaries = {}
    scores = {"incumbent": incumbent}
    for name in FEATURES:
        cue = np.concatenate(feature_ranks[name])
        scores[name] = cue
        summaries[name] = {
            "cue_only_tp": select(labels, guard, incumbent, cue, fold_ids),
            "cue_only_fold_ap": [average_precision(labels[fold_ids == f], cue[fold_ids == f]) for f in range(3)],
            "inc95_cue05": select(labels, guard, incumbent, 0.95*incumbent + 0.05*cue, fold_ids),
            "inc90_cue10": select(labels, guard, incumbent, 0.90*incumbent + 0.10*cue, fold_ids),
            "inc85_ctx10_cue05": select(labels, guard, incumbent, 0.85*incumbent + 0.10*context + 0.05*cue, fold_ids),
        }
    baseline = select(labels, guard, incumbent, incumbent, fold_ids)
    output = {
        "method": "explicit pseudo-color HSV/red-channel cues evaluated with scene-group OOF, protected core, fixed quota, and pool",
        "n": int(len(labels)), "positives": int(labels.sum()), "baseline_incumbent": baseline,
        "features": list(FEATURES), "results": summaries,
        "limits": "red hues depend on palette and camera display range; model rank inputs inherit existing checkpoint-selection caveats; not leaderboard evidence",
    }
    out = RESULTS / "pv_palette_color_cues_oof.json"
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS / "pv_palette_color_cues_oof_ranks.npz",
                        **{name: scores[name] for name in FEATURES}, y=labels, fold_ids=fold_ids)
    print(json.dumps({"baseline": baseline, "results": summaries, "saved": str(out)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
