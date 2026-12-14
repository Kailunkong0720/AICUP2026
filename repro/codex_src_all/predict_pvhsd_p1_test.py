"""Score color-IR test panels with the external PV-HSD-2025 YOLOv8-P1 model.

This script performs inference only. It writes separate score artifacts and
does not alter any submission JSON or source data.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
RESULTS = ROOT / "results"
BASE = RESULTS / "baseline_current_0.8798597.json"
ROWS = RESULTS / "preds_test_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json"
WEIGHTS = ROOT / "cache" / "hf" / "pv_hsd_2025" / "yolov8-p1-weights" / "pvhsd2025-yolov8s-p1.pt"
OUT_NPZ = RESULTS / "pvhsd_p1_test_scores.npz"
OUT_JSON = RESULTS / "pvhsd_p1_test_inference.json"
IMAGE_SIZE = 640
CONFIDENCE = 0.01


def main() -> None:
    from ultralytics import YOLO

    base = json.loads(BASE.read_text(encoding="utf-8"))
    rows = json.loads(ROWS.read_text(encoding="utf-8"))
    keys = [(str(row["image"]), int(row["base_object_index"])) for row in rows]
    if len(keys) != 16336 or len(set(keys)) != len(keys):
        raise RuntimeError(f"expected 16,336 unique color-panel rows, got {len(keys)}")
    image_names = sorted({key[0] for key in keys})
    if len(image_names) != 200:
        raise RuntimeError(f"expected 200 color test images, got {len(image_names)}")
    for image, index in keys:
        if image not in base or index >= len(base[image]):
            raise RuntimeError(f"scored panel does not align with baseline JSON: {image}/{index}")

    image_paths = [SOURCE / "9_30_test_set" / Path(*image.split("/")) for image in image_names]
    missing = [str(path) for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing test IR images: {missing[:3]}")

    rows_by_image: dict[str, list[tuple[int, np.ndarray]]] = {}
    for image, index in keys:
        points = np.asarray(base[image][index]["points"], dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 3:
            raise RuntimeError(f"invalid panel polygon {image}/{index}")
        rows_by_image.setdefault(image, []).append((index, points))

    model = YOLO(str(WEIGHTS), task="detect")
    score_by_key = {key: 0.0 for key in keys}
    image_stats = []
    start = time.time()
    for batch_start in range(0, len(image_paths), 32):
        paths = image_paths[batch_start:batch_start + 32]
        results = model.predict(
            source=[str(path) for path in paths],
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            max_det=300,
            device=0,
            verbose=False,
            save=False,
        )
        for result in results:
            image = "test/IR/image/" + Path(result.path).name
            polygons = rows_by_image[image]
            boxes = (
                result.boxes.xyxy.detach().float().cpu().numpy()
                if result.boxes is not None and len(result.boxes)
                else np.zeros((0, 4), dtype=np.float32)
            )
            confidences = (
                result.boxes.conf.detach().float().cpu().numpy()
                if result.boxes is not None and len(result.boxes)
                else np.zeros(0, dtype=np.float32)
            )
            centers = 0.5 * (boxes[:, :2] + boxes[:, 2:])
            assigned = 0
            for index, polygon in polygons:
                contour = polygon.reshape(-1, 1, 2)
                inside = np.asarray(
                    [cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0 for x, y in centers],
                    dtype=bool,
                )
                if inside.any():
                    score_by_key[(image, index)] = float(np.max(confidences[inside]))
                    assigned += 1
            image_stats.append({
                "image": image,
                "panel_count": len(polygons),
                "detected_boxes": int(len(boxes)),
                "panels_with_detection": int(assigned),
                "max_box_confidence": float(confidences.max()) if len(confidences) else 0.0,
            })
        done = min(batch_start + len(paths), len(image_paths))
        print(json.dumps({"stage": "progress", "images_done": done, "images_total": len(image_paths),
                          "elapsed_seconds": round(time.time() - start, 1)}, ensure_ascii=False), flush=True)

    scores = np.asarray([score_by_key[key] for key in keys], dtype=np.float32)
    if not np.isfinite(scores).all():
        raise RuntimeError("P1 produced non-finite panel scores")
    np.savez_compressed(
        OUT_NPZ,
        image=np.asarray([key[0] for key in keys]),
        object_index=np.asarray([key[1] for key in keys], dtype=np.int32),
        p1_panel_score=scores,
    )
    result = {
        "method": "PV-HSD-2025 YOLOv8s-P1 box confidence, assigned by detection-center-in-panel",
        "checkpoint_revision": "c6ac43a5fd94972dc221ec12b33956a112299d8d",
        "checkpoint_sha256": __import__("hashlib").sha256(WEIGHTS.read_bytes()).hexdigest(),
        "image_size": IMAGE_SIZE,
        "confidence_threshold": CONFIDENCE,
        "test_images": len(image_names),
        "test_color_panels": len(keys),
        "total_boxes": sum(item["detected_boxes"] for item in image_stats),
        "panels_with_detection": int((scores > 0).sum()),
        "score_quantiles": {str(q): float(np.quantile(scores, q)) for q in (0.5, 0.9, 0.95, 0.99, 0.999, 1.0)},
        "scores_npz": str(OUT_NPZ),
        "per_image": image_stats,
        "elapsed_seconds": round(time.time() - start, 1),
        "license_note": "HF model card metadata says Apache-2.0 while its card text limits use to academic research; this artifact is for evaluation pending license confirmation.",
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_image"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
