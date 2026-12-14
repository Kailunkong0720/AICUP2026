"""Research-only evaluation of the PV-HSD-2025 YOLOv8-P1 hotspot detector.

No AIDEA labels are used to train or tune this external detector. Each predicted
box is assigned to an AIDEA panel only when its centre lies inside that panel.
The report includes all-negative source groups as a false-alert audit.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import rankdata

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
IMAGE_DIR = WORK / "color_val" / "IR"
LABEL_DIR = SOURCE / "9_16_train_set" / "train" / "IR" / "label"
WEIGHTS = ROOT / "cache" / "hf" / "pv_hsd_2025" / "yolov8-p1-weights" / "pvhsd2025-yolov8s-p1.pt"
RESULTS = ROOT / "results"
LOG = ROOT / "logs" / "pvhsd_p1_group_oof.log"
OUT_JSON = RESULTS / "pvhsd_p1_group_oof.json"
OUT_NPZ = RESULTS / "pvhsd_p1_group_oof_scores.npz"
REFERENCE = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
META = RESULTS / "pv_size_conditional_rank_oof_features.npz"
CHECKPOINT_REVISION = "c6ac43a5fd94972dc221ec12b33956a112299d8d"
IMAGE_SIZE = 640
BOX_CONFIDENCE = 0.01
BLEND_ALPHA = 0.05
GLOBAL_RATE = 900 / 16377

for directory in (RESULTS, LOG.parent):
    directory.mkdir(parents=True, exist_ok=True)
if LOG.exists():
    LOG.unlink()


def log(obj):
    line = json.dumps(obj, ensure_ascii=False)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def rank01(values):
    values = np.asarray(values, dtype=np.float64)
    if len(values) <= 1:
        return np.full(len(values), 0.5, dtype=np.float64)
    return (rankdata(values, method="average") - 1) / (len(values) - 1)


def average_precision(y, score):
    y = np.asarray(y, dtype=np.uint8)
    if not y.sum():
        return None
    order = np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")
    sorted_y = y[order]
    return float((np.cumsum(sorted_y) / np.arange(1, len(sorted_y) + 1) * sorted_y).sum() / sorted_y.sum())


def quota_metrics(y, guard, score, folds):
    quota = round(len(y) * GLOBAL_RATE)
    core = round(quota * (790 / 900))
    pool = min(len(y), max(core, round(len(y) * (1400 / 16377))))
    order = np.argsort(-guard, kind="stable")
    available = order[core:pool]
    selected = np.r_[order[:core], available[np.argsort(-score[available], kind="stable")[: quota - core]]]
    return {
        "tp": int(y[selected].sum()),
        "quota": int(quota),
        "fold_tp": [int(y[selected[folds[selected] == f]].sum()) for f in range(3)],
        "fold_ap": [average_precision(y[folds == f], score[folds == f]) for f in range(3)],
    }


def load_group_map(ids):
    path = SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        mapping = {row["frame_id"]: row["group"] for row in csv.DictReader(stream)}
    missing = sorted(set(ids.astype(str)) - set(mapping))
    if missing:
        raise RuntimeError(f"group map lacks IDs: {missing[:5]}")
    return np.asarray([mapping[str(image_id)] for image_id in ids], dtype="U16")


def main():
    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)
    sys.path.insert(0, str(WORK))
    import hotspot_cls as H

    H.set_crop(64, 96)
    H.set_margin(0)
    X, y, ids = H.load_dataset()
    y = y.astype(np.uint8)
    ids = ids.astype(str)
    if not np.array_equal(np.sort(np.unique(ids)), np.sort(np.asarray([p.stem for p in LABEL_DIR.glob("*.json")]))):
        raise RuntimeError("cached AIDEA crop IDs do not match the available label files")

    # Rebuild row-to-polygon links in the same sorted image / annotation order
    # used by hotspot_cls.load_dataset, and verify the cached labels exactly.
    image_polygons = {}
    rebuilt_ids, rebuilt_y = [], []
    for label_path in sorted(LABEL_DIR.glob("*.json")):
        annotation = json.loads(label_path.read_text(encoding="utf-8"))
        shapes = [shape for shape in annotation["shapes"] if len(shape.get("points", [])) >= 3]
        rows = []
        for shape in shapes:
            rows.append((np.asarray(shape["points"], dtype=np.float32), len(rebuilt_ids)))
            rebuilt_ids.append(label_path.stem)
            rebuilt_y.append(1 if shape["label"] == "hotspot" else 0)
        image_polygons[label_path.stem] = rows
    if not np.array_equal(ids, np.asarray(rebuilt_ids, dtype=str)) or not np.array_equal(y, np.asarray(rebuilt_y, dtype=np.uint8)):
        raise RuntimeError("cached crop row order/labels differ from polygon annotations")

    fold_map = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    groups = load_group_map(ids)
    base = np.load(REFERENCE, allow_pickle=False)
    meta = np.load(META, allow_pickle=False)
    fold_rows = np.concatenate([np.flatnonzero(np.isin(ids, fold_map[str(f)])) for f in (0, 1, 2)])
    if not np.array_equal(y[fold_rows], base["y"].astype(np.uint8)):
        raise RuntimeError("fixed-quota reference labels do not match AIDEA rows")
    if not np.array_equal(ids[fold_rows], meta["ids"].astype(str)):
        raise RuntimeError("fixed-quota reference row order does not match AIDEA rows")
    row_to_oof = {int(row): i for i, row in enumerate(fold_rows)}
    y_oof = base["y"].astype(np.uint8)
    fold_oof = meta["fold_ids"].astype(np.uint8)
    guard = base["claude_rank"].astype(np.float64)
    incumbent = base["incumbent_rank"].astype(np.float64)

    from ultralytics import YOLO

    start = time.time()
    model = YOLO(str(WEIGHTS), task="detect")
    log({
        "stage": "start",
        "method": "external PV-HSD-2025 YOLOv8-P1 hotspot boxes mapped to AIDEA panel polygons",
        "checkpoint": str(WEIGHTS),
        "checkpoint_revision": CHECKPOINT_REVISION,
        "checkpoint_sha256": __import__("hashlib").sha256(WEIGHTS.read_bytes()).hexdigest(),
        "ultralytics_version": __import__("ultralytics").__version__,
        "model_names": model.names,
        "images": int(len(image_polygons)),
        "panels": int(len(y)),
        "positive_panels": int(y.sum()),
        "image_size": IMAGE_SIZE,
        "box_confidence": BOX_CONFIDENCE,
        "fixed_blend_alpha": BLEND_ALPHA,
        "license_note": "HF card metadata says Apache-2.0 while its text limits dataset/model resources to academic research; this is research-only and not a submission authorization.",
    })

    image_paths = [IMAGE_DIR / f"{image_id}.jpg" for image_id in sorted(image_polygons)]
    if any(not path.is_file() for path in image_paths):
        missing = [str(path) for path in image_paths if not path.is_file()]
        raise FileNotFoundError(f"missing pseudo-color validation images: {missing[:3]}")
    panel_scores = np.zeros(len(y), dtype=np.float32)
    detected_boxes = 0
    detected_images = 0
    for chunk_start in range(0, len(image_paths), 48):
        paths = image_paths[chunk_start : chunk_start + 48]
        results = model.predict(
            source=[str(path) for path in paths],
            imgsz=IMAGE_SIZE,
            conf=BOX_CONFIDENCE,
            max_det=300,
            device=0,
            verbose=False,
            save=False,
        )
        for result in results:
            image_id = Path(result.path).stem
            polygons = image_polygons[image_id]
            if result.boxes is None or len(result.boxes) == 0:
                continue
            boxes = result.boxes.xyxy.detach().float().cpu().numpy()
            confidences = result.boxes.conf.detach().float().cpu().numpy()
            centers = 0.5 * (boxes[:, :2] + boxes[:, 2:])
            detected_boxes += len(boxes)
            detected_images += 1
            for polygon, row in polygons:
                contour = polygon.reshape(-1, 1, 2)
                inside = np.asarray(
                    [cv2.pointPolygonTest(contour, (float(cx), float(cy)), False) >= 0 for cx, cy in centers],
                    dtype=bool,
                )
                if inside.any():
                    panel_scores[row] = float(np.max(confidences[inside]))
        log({
            "stage": "inference_progress",
            "images_done": min(chunk_start + len(paths), len(image_paths)),
            "images_total": len(image_paths),
            "detected_images": detected_images,
            "detected_boxes": detected_boxes,
            "elapsed_seconds": round(time.time() - start, 1),
        })

    oof_score = panel_scores[fold_rows]
    detector_rank = np.empty(len(oof_score), dtype=np.float64)
    for fold in (0, 1, 2):
        mask = fold_oof == fold
        detector_rank[mask] = rank01(oof_score[mask])
    blend_rank = (1.0 - BLEND_ALPHA) * incumbent + BLEND_ALPHA * detector_rank
    baseline_metrics = quota_metrics(y_oof, guard, incumbent, fold_oof)
    candidate_metrics = quota_metrics(y_oof, guard, blend_rank, fold_oof)
    per_fold = []
    for fold in (0, 1, 2):
        mask = fold_oof == fold
        per_fold.append({
            "fold": fold,
            "n": int(mask.sum()),
            "positives": int(y_oof[mask].sum()),
            "incumbent_ap": average_precision(y_oof[mask], incumbent[mask]),
            "detector_ap": average_precision(y_oof[mask], detector_rank[mask]),
            "blend_ap": average_precision(y_oof[mask], blend_rank[mask]),
        })

    group_tail = []
    for group in sorted(np.unique(groups).tolist()):
        mask = groups == group
        quota = max(1, round(mask.sum() * GLOBAL_RATE))
        chosen = np.flatnonzero(mask)[np.argsort(-panel_scores[mask], kind="stable")[:quota]]
        group_tail.append({
            "group": str(group),
            "panels": int(mask.sum()),
            "positives": int(y[mask].sum()),
            "local_quota": int(quota),
            "detector_tp_at_local_quota": int(y[chosen].sum()),
            "detector_fp_at_local_quota": int((1 - y[chosen]).sum()),
            "score_p95": float(np.quantile(panel_scores[mask], 0.95)),
            "score_p99": float(np.quantile(panel_scores[mask], 0.99)),
            "score_max": float(np.max(panel_scores[mask])),
            "panels_with_detection": int((panel_scores[mask] > 0).sum()),
        })

    result = {
        "method": "external PV-HSD-2025 YOLOv8-P1 box confidence mapped by detection-centre-in-panel; fixed 5% rank blend",
        "checkpoint_revision": CHECKPOINT_REVISION,
        "checkpoint_sha256": __import__("hashlib").sha256(WEIGHTS.read_bytes()).hexdigest(),
        "image_size": IMAGE_SIZE,
        "box_confidence": BOX_CONFIDENCE,
        "images": int(len(image_polygons)),
        "panels": int(len(y)),
        "positive_panels": int(y.sum()),
        "detected_boxes": int(detected_boxes),
        "images_with_detections": int(detected_images),
        "baseline_partial_oof_fixed_quota": baseline_metrics,
        "candidate_partial_oof_fixed_quota": candidate_metrics,
        "per_fold_oof": per_fold,
        "group_local_quota_and_false_alert_tail": group_tail,
        "caveats": [
            "OOF fixed-quota blend covers only the three positive-bearing folds, matching the existing partial reference; four negative-only groups are separately audited above.",
            "This is an external box detector evaluated as a panel-level rank cue; box mAP does not imply panel-ranking gains.",
            "The detector was not trained or tuned on AIDEA labels; all panel labels are used only for held-out scoring.",
            "HF card metadata declares Apache-2.0 but the card text says academic-research-only. This validation is research-only; it does not authorize a competition submission.",
        ],
        "elapsed_seconds": round(time.time() - start, 1),
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(
        OUT_NPZ,
        y=y_oof,
        fold_ids=fold_oof,
        p1_panel_score_oof=oof_score,
        p1_panel_rank_oof=detector_rank,
        incumbent_rank=incumbent,
        fixed_blend_rank=blend_rank,
    )
    log({"stage": "complete", "baseline": baseline_metrics, "candidate": candidate_metrics, "per_fold": per_fold, "group_tail": group_tail, "elapsed_seconds": result["elapsed_seconds"]})


if __name__ == "__main__":
    main()
