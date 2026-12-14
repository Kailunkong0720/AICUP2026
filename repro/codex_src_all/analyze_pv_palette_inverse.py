"""Measure palette-index inversion against the current luminance preprocessing.

This is a preprocessing diagnostic only. It does not train a model or modify
the source project. Validation grayscale images are rendered through the
test-fitted colour curve, JPEG-compressed, and decoded using both paths.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
CURVE_PATH = ROOT / "cache" / "test_ir_palette_curve.npy"
VAL_IDS = SOURCE / "work" / "val_ids.txt"
VAL_IMAGES = SOURCE / "9_16_train_set" / "train" / "IR" / "image"
OUT = ROOT / "results" / "pv_palette_inverse_diagnostic.json"


def read_image(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def normalize_luminance(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fg = gray[gray > 10]
    lo, hi = np.percentile(fg, [1, 99.5]) if fg.size > 100 else (0.0, 255.0)
    out = np.clip((gray - lo) / (hi - lo + 1e-6) * 170 + 50, 0, 255)
    out[gray <= 10] = 0
    return out.astype(np.uint8)


def nearest_index(rgb: np.ndarray, tree: cKDTree) -> np.ndarray:
    flat = rgb.reshape(-1, 3).astype(np.float32)
    result = np.empty(len(flat), dtype=np.uint8)
    for start in range(0, len(flat), 100_000):
        _, index = tree.query(flat[start : start + 100_000], k=1, workers=-1)
        result[start : start + len(index)] = index.astype(np.uint8)
    return result.reshape(rgb.shape[:2])


def normalize_index(index: np.ndarray, foreground: np.ndarray) -> np.ndarray:
    values = index[foreground]
    lo, hi = np.percentile(values, [1, 99.5]) if values.size > 100 else (0.0, 255.0)
    out = np.clip((index.astype(np.float32) - lo) / (hi - lo + 1e-6) * 170 + 50, 0, 255)
    out[~foreground] = 0
    return out.astype(np.uint8)


def main() -> None:
    if not CURVE_PATH.is_file():
        raise FileNotFoundError(CURVE_PATH)
    curve = np.load(CURVE_PATH).astype(np.float32)
    if curve.shape != (256, 3):
        raise RuntimeError(f"unexpected colour curve shape: {curve.shape}")
    ids = [x.strip() for x in VAL_IDS.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    if len(ids) != 104:
        raise RuntimeError(f"expected 104 held-out images, got {len(ids)}")

    tree = cKDTree(curve)
    image_rows = []
    for image_id in ids:
        gray_bgr = read_image(VAL_IMAGES / f"{image_id}.jpg")
        gray = cv2.cvtColor(gray_bgr, cv2.COLOR_BGR2GRAY)
        foreground = gray > 10
        lo, hi = np.percentile(gray[foreground], [1, 99.5])
        source_idx = np.clip((gray.astype(np.float32) - lo) / (hi - lo + 1e-6) * (235 - 32) + 32, 0, 255).astype(np.uint8)
        rgb = curve[source_idx]
        rgb[~foreground] = 0
        bgr = rgb[..., ::-1].round().clip(0, 255).astype(np.uint8)
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError(f"JPEG encode failed: {image_id}")
        pseudo = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

        current = normalize_luminance(pseudo)
        decoded = cv2.cvtColor(pseudo, cv2.COLOR_BGR2RGB)
        inferred = normalize_index(nearest_index(decoded, tree), foreground)
        target = normalize_index(gray, foreground)
        p = current[foreground].astype(np.float64)
        q = inferred[foreground].astype(np.float64)
        t = target[foreground].astype(np.float64)
        image_rows.append({
            "image": image_id,
            "foreground_pixels": int(foreground.sum()),
            "current_vs_target_spearman": float(spearmanr(p, t).statistic),
            "inverse_vs_target_spearman": float(spearmanr(q, t).statistic),
            "current_mae": float(np.mean(np.abs(p - t))),
            "inverse_mae": float(np.mean(np.abs(q - t))),
            "current_vs_inverse_spearman": float(spearmanr(p, q).statistic),
        })

    result = {
        "method": "render held-out grayscale images through the test-fitted RGB curve, JPEG q95, then compare current luminance preprocessing with nearest-curve-index inversion",
        "images": len(image_rows),
        "rendered_curve_window": [32, 235],
        "jpeg_quality": 95,
        "mean": {
            key: float(np.mean([row[key] for row in image_rows]))
            for key in ("current_vs_target_spearman", "inverse_vs_target_spearman", "current_mae", "inverse_mae", "current_vs_inverse_spearman")
        },
        "median": {
            key: float(np.median([row[key] for row in image_rows]))
            for key in ("current_vs_target_spearman", "inverse_vs_target_spearman", "current_mae", "inverse_mae", "current_vs_inverse_spearman")
        },
        "per_image": image_rows,
        "caveat": "Synthetic inversion tests preprocessing fidelity only; it is not a model OOF result or leaderboard score.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"mean": result["mean"], "median": result["median"], "output": str(OUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
