"""Build one fixed seed-consensus rank candidate from the full-data checkpoints."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
MODEL_DIR = ROOT / "models" / "pv_pairwise_bceckpt_final"
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
SEEDS = (151, 152, 153)
BASE = RESULTS / "submission_pv_palette_dg_protected790_pool1400.json"
INCUMBENT_PRED = RESULTS / "preds_test_pv_palette_dg.json"
RAW_IN = WORK / "preds_test_tta.json"
POLY_IN = WORK / "preds_test_v2b.json"
REASONS_IN = WORK / "reasons_TC.json"
OUT = RESULTS / "submission_pv_pairwise_bceckpt_a0257_seedconsensus025_top17swaps_protected790_pool1400.json"
PRED_OUT = RESULTS / "preds_test_pv_pairwise_bceckpt_a0257_seedconsensus025.json"
SUMMARY = RESULTS / "pv_pairwise_bceckpt_a0257_seedconsensus025_build.json"

WEIGHT = 0.257
CONSENSUS_LAMBDA = 0.25
PROTECT = 790
POOL = 1400
KEEP_SWAPS = 17
EXPECTED_COLOR_ROWS = 16336
EXPECTED_COLOR_HOTSPOTS = 900
BATCH = 384

sys.path.insert(0, str(WORK))
import hotspot_cls as H  # noqa: E402


def iou(a, b):
    try:
        A = np.asarray(a, dtype=np.float32).reshape(-1, 1, 2)
        B = np.asarray(b, dtype=np.float32).reshape(-1, 1, 2)
        area_a, area_b = cv2.contourArea(A), cv2.contourArea(B)
        if area_a <= 0 or area_b <= 0:
            return 0.0
        if cv2.isContourConvex(A) and cv2.isContourConvex(B):
            intersection, _ = cv2.intersectConvexConvex(A, B, handleNested=True)
            union = area_a + area_b - float(intersection)
            return float(intersection) / union if union > 0 else 0.0
        points = np.concatenate([A.reshape(-1, 2), B.reshape(-1, 2)], axis=0)
        lo = np.floor(points.min(axis=0)).astype(np.int32)
        hi = np.ceil(points.max(axis=0)).astype(np.int32)
        width, height = (hi - lo + 3).tolist()
        if width <= 0 or height <= 0 or width * height > 20_000_000:
            return 0.0
        shift = (1 - lo).astype(np.float32)
        aa = np.rint(A + shift.reshape(1, 1, 2)).astype(np.int32)
        bb = np.rint(B + shift.reshape(1, 1, 2)).astype(np.int32)
        ma, mb = np.zeros((height, width), np.uint8), np.zeros((height, width), np.uint8)
        cv2.fillPoly(ma, [aa], 1)
        cv2.fillPoly(mb, [bb], 1)
        union = np.count_nonzero(cv2.bitwise_or(ma, mb))
        return float(np.count_nonzero(cv2.bitwise_and(ma, mb))) / union if union else 0.0
    except Exception:
        return 0.0


def assign(a, b, threshold=0.65):
    if not a or not b:
        return {}
    matrix = np.asarray([[iou(x, y) for y in b] for x in a], dtype=np.float32)
    rows, cols = linear_sum_assignment(-matrix)
    return {int(i): int(j) for i, j in zip(rows, cols) if matrix[i, j] >= threshold}


def rank01(values):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return np.full(len(values), 0.5)
    return (rankdata(values, method="average") - 1) / (len(values) - 1)


def predict(model, X):
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(X), BATCH):
            xb = torch.from_numpy(np.asarray(X[start:start+BATCH], dtype=np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).reshape(-1).float()
            values.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(values) if values else np.zeros(0, dtype=np.float32)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for panel scoring")
    torch.set_num_threads(8)
    H.set_crop(64, 96)
    H.set_margin(0)
    raw = json.loads(RAW_IN.read_text(encoding="utf-8"))
    poly = json.loads(POLY_IN.read_text(encoding="utf-8"))
    base = json.loads(BASE.read_text(encoding="utf-8"))
    reasons = json.loads(REASONS_IN.read_text(encoding="utf-8"))
    incumbent_rows = json.loads(INCUMBENT_PRED.read_text(encoding="utf-8"))
    keys = [(row["image"], int(row["base_object_index"])) for row in incumbent_rows]
    if len(keys) != EXPECTED_COLOR_ROWS or len(set(keys)) != len(keys):
        raise RuntimeError("test prediction rows do not match expected unique panel keys")

    models = {}
    for seed in SEEDS:
        path = MODEL_DIR / f"pv_pairwise_bceckpt_all_s{seed}.pt"
        model = H.build_model(ARCH).cuda().eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        models[seed] = model
    print(json.dumps({"stage": "models_loaded", "seeds": SEEDS}), flush=True)

    seed_scores = {seed: {} for seed in SEEDS}
    color_images = set()
    raw_panels = 0
    for image, objects in raw.items():
        if "/IR/" not in image or image not in poly or image not in base:
            continue
        color = [(i, obj) for i, obj in enumerate(objects)
                 if obj.get("color", False) and "hot" in obj and len(obj.get("points", [])) >= 3]
        if not color:
            continue
        color_images.add(image)
        image_path = SOURCE / "9_30_test_set" / Path(*image.split("/"))
        gray = H.read_gray(str(image_path))
        polygons = [obj["points"] for _, obj in color]
        median, std = H.image_stats(gray, polygons)
        X = np.stack([H.make_input(gray, polygon, median, std) for polygon in polygons])
        probabilities = {seed: predict(model, X) for seed, model in models.items()}

        poly_objects = poly[image]
        base_objects = base[image]
        base_ix = [i for i, obj in enumerate(base_objects)
                   if obj.get("label") in ("solar_panel", "hotspot")]
        raw_to_poly = assign([obj["points"] for _, obj in color],
                             [obj["points_v2"] for obj in poly_objects])
        base_to_poly = assign([base_objects[i]["points"] for i in base_ix],
                              [obj["points_v2"] for obj in poly_objects])
        poly_to_base = {pidx: base_ix[bidx] for bidx, pidx in base_to_poly.items()}
        for pos, _ in enumerate(color):
            pidx = raw_to_poly.get(pos)
            if pidx is None or pidx not in poly_to_base:
                continue
            key = (image, int(poly_to_base[pidx]))
            for seed in SEEDS:
                if key in seed_scores[seed]:
                    raise RuntimeError(f"duplicate score mapping for {key}")
                seed_scores[seed][key] = float(probabilities[seed][pos])
        raw_panels += len(color)
        if len(color_images) % 40 == 0:
            print(json.dumps({"stage": "inference", "images": len(color_images),
                              "raw_panels": raw_panels}), flush=True)

    del models
    torch.cuda.empty_cache()
    if any(len(seed_scores[seed]) != len(keys) or set(seed_scores[seed]) != set(keys)
           for seed in SEEDS):
        raise RuntimeError("per-seed predictions do not align to all submission color panels")

    probabilities = np.asarray([[seed_scores[s][key] for key in keys] for s in SEEDS])
    seed_ranks = np.asarray([rank01(prob) for prob in probabilities])
    mean_rank = seed_ranks.mean(axis=0)
    rank_sd = seed_ranks.std(axis=0)
    consensus_rank = mean_rank - CONSENSUS_LAMBDA * rank_sd

    claude = np.asarray([row["claude_mix_score"] for row in incumbent_rows], dtype=np.float64)
    old_model = np.asarray([row["palette_dg_probability"] for row in incumbent_rows], dtype=np.float64)
    claude_rank = rank01(claude)
    incumbent_rank = rank01(0.75 * claude_rank + 0.25 * rank01(old_model))
    combined = (1 - WEIGHT) * incumbent_rank + WEIGHT * consensus_rank
    scored = set(keys)
    color_keys = {image for image, _ in keys}

    old_hotspots = {(image, i) for image in color_keys for i, obj in enumerate(base[image])
                    if obj.get("label") == "hotspot"}
    if len(old_hotspots) != EXPECTED_COLOR_HOTSPOTS:
        raise RuntimeError(f"expected {EXPECTED_COLOR_HOTSPOTS} color hotspots, got {len(old_hotspots)}")
    fixed_unmatched = old_hotspots - scored
    remaining = len(old_hotspots) - len(fixed_unmatched)
    protect = min(PROTECT, remaining, len(keys))
    guard_order = np.argsort(-claude_rank, kind="stable")
    protected = {keys[int(i)] for i in guard_order[:protect]}
    pool_order = guard_order[:min(POOL, len(keys))]
    available = pool_order[protect:]
    extra = remaining - len(protected)
    if extra < 0 or extra > len(available):
        raise RuntimeError("candidate pool cannot fill the fixed hotspot quota")
    selected = set(fixed_unmatched) | protected
    selected.update(keys[int(i)] for i in available[np.argsort(-combined[available], kind="stable")[:extra]])

    full = copy.deepcopy(base)
    for image in color_keys:
        eo_key = image.replace("/IR/", "/EO/")
        reason = reasons["hotspot_eo_crack" if any(obj.get("label") == "crack"
                                                   for obj in full.get(eo_key, [])) else "hotspot_eo_ok"]
        for i, obj in enumerate(full[image]):
            key = (image, i)
            if key not in scored:
                continue
            if key in selected:
                obj["label"] = "hotspot"
                obj["reason"] = reason
            else:
                obj["label"] = "solar_panel"
                obj.pop("reason", None)

    additions, removals = [], []
    for image in color_keys:
        for i, old in enumerate(base[image]):
            if old.get("label") == full[image][i].get("label"):
                continue
            key = (image, i)
            (additions if full[image][i].get("label") == "hotspot" else removals).append(key)
    if len(additions) != len(removals) or len(additions) < KEEP_SWAPS:
        raise RuntimeError("invalid supported swap count")
    key_index = {key: i for i, key in enumerate(keys)}
    top_add = sorted(additions, key=lambda key: (-combined[key_index[key]], key))[:KEEP_SWAPS]
    top_remove = sorted(removals, key=lambda key: (combined[key_index[key]], key))[:KEEP_SWAPS]
    candidate = copy.deepcopy(base)
    for image, i in top_add:
        candidate[image][i]["label"] = "hotspot"
        candidate[image][i]["reason"] = full[image][i]["reason"]
    for image, i in top_remove:
        candidate[image][i]["label"] = "solar_panel"
        candidate[image][i].pop("reason", None)

    for image, objects in base.items():
        if len(candidate[image]) != len(objects) or len(full[image]) != len(objects):
            raise RuntimeError(f"object count changed for {image}")
        for i, obj in enumerate(objects):
            if candidate[image][i].get("points") != obj.get("points"):
                raise RuntimeError(f"polygon geometry changed: {image}/{i}")
            if image not in color_keys and candidate[image][i] != obj:
                raise RuntimeError(f"non-color prediction changed: {image}/{i}")
    hotspot_count = sum(obj.get("label") == "hotspot" for rows in base.values() for obj in rows)
    if sum(obj.get("label") == "hotspot" for rows in candidate.values() for obj in rows) != hotspot_count:
        raise RuntimeError("total hotspot count changed")

    OUT.write_text(json.dumps(candidate, ensure_ascii=False, allow_nan=False,
                              separators=(",", ":")), encoding="utf-8")
    pred_rows = []
    for i, row in enumerate(incumbent_rows):
        pred_rows.append({**row,
                          "seed_probabilities": {str(seed): float(probabilities[j, i])
                                                 for j, seed in enumerate(SEEDS)},
                          "mean_seed_rank": float(mean_rank[i]),
                          "seed_rank_std": float(rank_sd[i]),
                          "consensus_rank": float(consensus_rank[i]),
                          "combined_rank": float(combined[i]),
                          "consensus_lambda": CONSENSUS_LAMBDA,
                          "blend_weight": WEIGHT})
    PRED_OUT.write_text(json.dumps(pred_rows, ensure_ascii=False, allow_nan=False,
                                   separators=(",", ":")), encoding="utf-8")
    summary = {
        "candidate": str(OUT),
        "prediction_scores": str(PRED_OUT),
        "base_submission": str(BASE),
        "best_known_AIDEA_score": 0.8749573,
        "candidate_AIDEA_score": None,
        "model": ARCH,
        "final_model_seeds": list(SEEDS),
        "policy": {
            "pairwise_rank": "mean(seed rank) - 0.25 * std(seed rank)",
            "consensus_lambda": CONSENSUS_LAMBDA,
            "incumbent_rank_weight": 1 - WEIGHT,
            "pairwise_rank_weight": WEIGHT,
            "protected_core": protect,
            "pool": min(POOL, len(keys)),
            "partial_swaps": KEEP_SWAPS,
        },
        "supported_full_swaps": len(additions),
        "changed_labels_vs_base": 2 * KEEP_SWAPS,
        "test_color_images": len(color_images),
        "test_color_rows": len(keys),
        "raw_color_panels": raw_panels,
        "hotspot_quota_preserved": hotspot_count,
        "geometry_and_non_color_predictions_preserved": True,
        "oof_reference": json.loads((RESULTS / "pv_pairwise_seed_consensus_oof.json")
                                     .read_text(encoding="utf-8")),
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
