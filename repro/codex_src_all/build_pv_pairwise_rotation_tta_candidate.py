"""Build a rotation-TTA 0.257/17-swap candidate without touching the incumbent."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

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
PRED_OUT = RESULTS / "preds_test_pv_pairwise_bceckpt_a0257_rot90tta.json"
FULL_OUT = RESULTS / "submission_pv_pairwise_bceckpt_a0257_rot90tta_protected790_pool1400.json"
TOP17_OUT = RESULTS / "submission_pv_pairwise_bceckpt_a0257_rot90tta_top17swaps_protected790_pool1400.json"
SUMMARY = RESULTS / "pv_pairwise_bceckpt_a0257_rot90tta_build.json"
WEIGHT = 0.257
PROTECT = 790
POOL = 1400
KEEP_SWAPS = 17
EXPECTED_HOTSPOTS = 900
EXPECTED_COLOR_ROWS = 16336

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
    mat = np.asarray([[iou(x, y) for y in b] for x in a], dtype=np.float32)
    rows, cols = linear_sum_assignment(-mat)
    return {int(i): int(j) for i, j in zip(rows, cols) if mat[i, j] >= threshold}


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    rank = np.empty(len(x), dtype=np.float64)
    rank[order] = np.arange(len(x), dtype=np.float64) / max(len(x) - 1, 1)
    return rank


def predict(model, X, batch=384):
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(X), batch):
            xb = torch.from_numpy(np.asarray(X[start:start + batch], dtype=np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(xb).reshape(-1).float()
            out.append(torch.sigmoid(z).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for panel scoring")
    H.set_crop(64, 96)
    H.set_margin(0)
    raw = json.loads(RAW_IN.read_text(encoding="utf-8"))
    poly = json.loads(POLY_IN.read_text(encoding="utf-8"))
    base = json.loads(BASE.read_text(encoding="utf-8"))
    reasons = json.loads(REASONS_IN.read_text(encoding="utf-8"))
    incumbent_rows = json.loads(INCUMBENT_PRED.read_text(encoding="utf-8"))
    keys = [(r["image"], int(r["base_object_index"])) for r in incumbent_rows]
    if len(keys) != EXPECTED_COLOR_ROWS or len(set(keys)) != len(keys):
        raise RuntimeError(f"expected {EXPECTED_COLOR_ROWS} unique panel IDs")

    models = []
    for seed in SEEDS:
        path = MODEL_DIR / f"pv_pairwise_bceckpt_all_s{seed}.pt"
        model = H.build_model(ARCH).cuda().eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        models.append(model)
    print(json.dumps({"stage": "models_loaded", "seeds": SEEDS}), flush=True)

    pairwise_scores = {}
    color_images = set()
    raw_panels = 0
    for image, objects in raw.items():
        if "/IR/" not in image or image not in poly or image not in base:
            continue
        color = [(i, o) for i, o in enumerate(objects)
                 if o.get("color", False) and "hot" in o and len(o.get("points", [])) >= 3]
        if not color:
            continue
        color_images.add(image)
        image_path = SOURCE / "9_30_test_set" / Path(*image.split("/"))
        gray = H.read_gray(str(image_path))
        polygons = [o["points"] for _, o in color]
        med, std = H.image_stats(gray, polygons)
        X = np.stack([H.make_input(gray, p, med, std) for p in polygons])
        X90 = np.rot90(X, k=1, axes=(2, 3)).copy()
        X270 = np.rot90(X, k=3, axes=(2, 3)).copy()
        probabilities = np.mean([
            predict(model, view)
            for model in models
            for view in (X, X90, X270)
        ], axis=0)

        poly_objects = poly[image]
        base_objects = base[image]
        base_ix = [i for i, obj in enumerate(base_objects)
                   if obj.get("label") in ("solar_panel", "hotspot")]
        raw_to_poly = assign([o["points"] for _, o in color],
                             [o["points_v2"] for o in poly_objects])
        base_to_poly = assign([base_objects[i]["points"] for i in base_ix],
                              [o["points_v2"] for o in poly_objects])
        poly_to_base = {pidx: base_ix[bidx] for bidx, pidx in base_to_poly.items()}
        for pos, _ in enumerate(color):
            pidx = raw_to_poly.get(pos)
            if pidx is None or pidx not in poly_to_base:
                continue
            key = (image, int(poly_to_base[pidx]))
            if key in pairwise_scores:
                raise RuntimeError(f"duplicate raw-to-submission panel mapping: {key}")
            pairwise_scores[key] = float(probabilities[pos])
        raw_panels += len(color)
        if len(color_images) % 40 == 0:
            print(json.dumps({"stage": "inference", "images": len(color_images),
                              "raw_panels": raw_panels, "matched": len(pairwise_scores)}), flush=True)

    del models
    torch.cuda.empty_cache()
    if len(pairwise_scores) != len(keys) or set(pairwise_scores) != set(keys):
        raise RuntimeError(f"scores align to {len(pairwise_scores)}/{len(keys)} panel rows")

    claude = np.asarray([r["claude_mix_score"] for r in incumbent_rows], dtype=np.float64)
    old_model = np.asarray([r["palette_dg_probability"] for r in incumbent_rows], dtype=np.float64)
    new_model = np.asarray([pairwise_scores[k] for k in keys], dtype=np.float64)
    claude_rank = rank01(claude)
    incumbent_rank = rank01(0.75 * claude_rank + 0.25 * rank01(old_model))
    pairwise_rank = rank01(new_model)
    combined = (1 - WEIGHT) * incumbent_rank + WEIGHT * pairwise_rank

    color_keys = {key for key, _ in keys}
    scored_keys = set(keys)
    old_hotspots = {(image, i) for image in color_keys for i, obj in enumerate(base[image])
                    if obj.get("label") == "hotspot"}
    target = len(old_hotspots)
    if target != EXPECTED_HOTSPOTS:
        raise RuntimeError(f"expected {EXPECTED_HOTSPOTS} color hotspots, got {target}")
    fixed_unmatched = old_hotspots - set(keys)
    remaining = target - len(fixed_unmatched)
    protect = min(PROTECT, remaining, len(keys))
    guard_order = np.argsort(-claude_rank, kind="stable")
    protected = {keys[int(i)] for i in guard_order[:protect]}
    pool_order = guard_order[:min(POOL, len(keys))]
    available = pool_order[protect:]
    extra = remaining - len(protected)
    if extra < 0 or extra > len(available):
        raise RuntimeError("candidate pool cannot fill the fixed hotspot quota")
    selected = set(fixed_unmatched) | protected
    if extra:
        selected.update(keys[int(i)] for i in available[np.argsort(-combined[available], kind="stable")[:extra]])

    full = copy.deepcopy(base)
    for image in color_keys:
        eo_key = image.replace("/IR/", "/EO/")
        reason = reasons["hotspot_eo_crack" if any(o.get("label") == "crack"
                                                    for o in full.get(eo_key, [])) else "hotspot_eo_ok"]
        for i, obj in enumerate(full[image]):
            key = (image, i)
            if key not in scored_keys:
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
        raise RuntimeError(f"invalid supported swap count: {len(additions)} add, {len(removals)} remove")
    key_index = {key: i for i, key in enumerate(keys)}
    top_add = sorted(additions, key=lambda key: (-combined[key_index[key]], key))[:KEEP_SWAPS]
    top_remove = sorted(removals, key=lambda key: (combined[key_index[key]], key))[:KEEP_SWAPS]
    top17 = copy.deepcopy(base)
    for image, i in top_add:
        top17[image][i]["label"] = "hotspot"
        top17[image][i]["reason"] = full[image][i]["reason"]
    for image, i in top_remove:
        top17[image][i]["label"] = "solar_panel"
        top17[image][i].pop("reason", None)

    for label, sub in (("full", full), ("top17", top17)):
        if list(sub) != list(base):
            raise RuntimeError(f"{label}: image-key order changed")
        for image, objects in base.items():
            if len(sub[image]) != len(objects):
                raise RuntimeError(f"{label}: object count changed in {image}")
            for i, obj in enumerate(objects):
                if sub[image][i].get("points") != obj.get("points"):
                    raise RuntimeError(f"{label}: polygon geometry changed {image}/{i}")
                if image not in color_keys and sub[image][i] != obj:
                    raise RuntimeError(f"{label}: non-color prediction changed {image}/{i}")
    base_quota = sum(o.get("label") == "hotspot" for rows in base.values() for o in rows)
    for label, sub in (("full", full), ("top17", top17)):
        got = sum(o.get("label") == "hotspot" for rows in sub.values() for o in rows)
        if got != base_quota:
            raise RuntimeError(f"{label}: total hotspot count changed {base_quota} -> {got}")

    FULL_OUT.write_text(json.dumps(full, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    TOP17_OUT.write_text(json.dumps(top17, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    pred_rows = [{**row, "pairwise_loss_probability": float(new_model[i]),
                  "pairwise_loss_rank": float(pairwise_rank[i]),
                  "combined_rank": float(combined[i]), "blend_weight": WEIGHT,
                  "tta": ["identity", "rot90", "rot270"]}
                 for i, row in enumerate(incumbent_rows)]
    PRED_OUT.write_text(json.dumps(pred_rows, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    summary = {
        "candidate": str(TOP17_OUT),
        "full_candidate": str(FULL_OUT),
        "prediction_scores": str(PRED_OUT),
        "base_submission": str(BASE),
        "best_known_AIDEA_score": 0.8749573,
        "candidate_AIDEA_score": None,
        "model": ARCH,
        "final_model_seeds": list(SEEDS),
        "tta": ["identity", "rot90", "rot270"],
        "blend": {"incumbent_rank": 1 - WEIGHT, "pairwise_rank": WEIGHT},
        "protected_core": protect,
        "pool": min(POOL, len(keys)),
        "supported_full_swaps": len(additions),
        "kept_partial_swaps": KEEP_SWAPS,
        "changed_labels_vs_base": 2 * KEEP_SWAPS,
        "test_color_images": len(color_images),
        "test_color_rows": len(keys),
        "raw_color_panels": raw_panels,
        "hotspot_quota_preserved": base_quota,
        "geometry_and_non_color_predictions_preserved": True,
        "oof_reference": {
            "identity_quota_tp": 405,
            "identity_rot_mean_probability_quota_tp": 407,
            "fold_tp_identity": [190, 177, 38],
            "fold_tp_identity_rot_mean": [190, 179, 38],
            "caveat": "the +2 OOF gain is concentrated in G04 and is not a leaderboard result",
        },
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
