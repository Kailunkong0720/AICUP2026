"""Build a protected-pool AIDEA candidate from the nested-OOF pairwise model."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import cv2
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
PRED_OUT = RESULTS / "preds_test_pv_pairwise_bceckpt_c005_core850.json"
SUB_OUT = RESULTS / "submission_pv_palette_pairwise_bceckpt_c005_core850_pool1400.json"
BUILD_OUT = RESULTS / "pv_palette_pairwise_bceckpt_c005_core850_build.json"
NEW_WEIGHT = 0.05
PROTECT = 850
POOL = 1400
EXPECTED_HOTSPOTS = 900
EXPECTED_COLOR_ROWS = 16336

sys.path.insert(0, str(WORK))
import hotspot_cls as H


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
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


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
    original = json.loads(BASE.read_text(encoding="utf-8"))
    reasons = json.loads(REASONS_IN.read_text(encoding="utf-8"))
    incumbent_rows = json.loads(INCUMBENT_PRED.read_text(encoding="utf-8"))
    inc_keys = [(r["image"], int(r["base_object_index"])) for r in incumbent_rows]
    if len(inc_keys) != EXPECTED_COLOR_ROWS or len(set(inc_keys)) != len(inc_keys):
        raise RuntimeError(f"incumbent rows must be {EXPECTED_COLOR_ROWS} unique panel IDs")
    if any(not np.isfinite(r["claude_mix_score"]) or not np.isfinite(r["palette_dg_probability"])
           for r in incumbent_rows):
        raise RuntimeError("incumbent scoring rows contain non-finite values")
    inc_index = {key: i for i, key in enumerate(inc_keys)}

    models = []
    for seed in SEEDS:
        path = MODEL_DIR / f"pv_pairwise_bceckpt_all_s{seed}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        model = H.build_model(ARCH).cuda().eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        models.append(model)
    print(json.dumps({"stage": "models_loaded", "seeds": SEEDS}, ensure_ascii=False), flush=True)

    pairwise_scores = {}
    color_images = set()
    raw_panels = 0
    for key, objects in raw.items():
        if "/IR/" not in key or key not in poly or key not in original:
            continue
        color = [(i, o) for i, o in enumerate(objects)
                 if o.get("color", False) and "hot" in o and len(o.get("points", [])) >= 3]
        if not color:
            continue
        color_images.add(key)
        img_path = SOURCE / "9_30_test_set" / Path(*key.split("/"))
        gray = H.read_gray(str(img_path))
        polygons = [o["points"] for _, o in color]
        med, std = H.image_stats(gray, polygons)
        X = np.stack([H.make_input(gray, p, med, std) for p in polygons])
        probabilities = np.mean([predict(m, X) for m in models], axis=0)

        poly_objects = poly[key]
        base_objects = original[key]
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
            panel_key = (key, int(poly_to_base[pidx]))
            if panel_key in pairwise_scores:
                raise RuntimeError(f"duplicate raw-to-submission panel mapping: {panel_key}")
            pairwise_scores[panel_key] = float(probabilities[pos])
        raw_panels += len(color)
        if len(color_images) % 40 == 0:
            print(json.dumps({"stage": "inference", "images": len(color_images),
                              "raw_panels": raw_panels, "matched": len(pairwise_scores)}), flush=True)

    del models
    torch.cuda.empty_cache()
    if len(pairwise_scores) != len(inc_keys) or set(pairwise_scores) != set(inc_keys):
        raise RuntimeError(f"new scores align to {len(pairwise_scores)}/{len(inc_keys)} incumbent panels")

    claude = np.asarray([r["claude_mix_score"] for r in incumbent_rows], dtype=np.float64)
    old_model = np.asarray([r["palette_dg_probability"] for r in incumbent_rows], dtype=np.float64)
    new_model = np.asarray([pairwise_scores[k] for k in inc_keys], dtype=np.float64)
    claude_rank = rank01(claude)
    incumbent_rank = rank01(0.75 * claude_rank + 0.25 * rank01(old_model))
    pairwise_rank = rank01(new_model)
    combined = (1.0 - NEW_WEIGHT) * incumbent_rank + NEW_WEIGHT * pairwise_rank

    color_keys = {key for key, _ in inc_keys}
    old_hotspots = {(key, i) for key in color_keys for i, obj in enumerate(original[key])
                    if obj.get("label") == "hotspot"}
    target = len(old_hotspots)
    if target != EXPECTED_HOTSPOTS:
        raise RuntimeError(f"base color-hotspot quota is {target}, expected {EXPECTED_HOTSPOTS}")
    fixed_unmatched = old_hotspots - set(inc_keys)
    remaining = target - len(fixed_unmatched)
    protect = min(PROTECT, remaining, len(inc_keys))
    order = np.argsort(-claude_rank, kind="stable")
    protected = {inc_keys[int(i)] for i in order[:protect]}
    pool_order = order[:min(POOL, len(order))]
    available = pool_order[protect:]
    extra = remaining - len(protected)
    if extra < 0 or extra > len(available):
        raise RuntimeError(f"cannot fill quota from protected pool: remaining={remaining}, pool={len(available)}")
    selected = set(fixed_unmatched) | protected
    if extra:
        selected.update(inc_keys[int(i)] for i in available[np.argsort(-combined[available], kind="stable")[:extra]])
    if len(selected) != target:
        raise RuntimeError(f"selected {len(selected)} hotspots, expected {target}")

    sub = copy.deepcopy(original)
    changes = 0
    for key in color_keys:
        eo_key = key.replace("/IR/", "/EO/")
        reason = reasons["hotspot_eo_crack" if any(o.get("label") == "crack"
                                                   for o in sub.get(eo_key, [])) else "hotspot_eo_ok"]
        for i, obj in enumerate(sub[key]):
            panel_key = (key, i)
            if panel_key not in inc_index:
                continue
            label = "hotspot" if panel_key in selected else "solar_panel"
            if obj.get("label") != label:
                changes += 1
            obj["label"] = label
            if label == "hotspot":
                obj["reason"] = reason
            else:
                obj.pop("reason", None)

    if list(sub) != list(original):
        raise RuntimeError("submission image key order changed")
    for key, old_objects in original.items():
        if len(sub[key]) != len(old_objects):
            raise RuntimeError(f"object count changed: {key}")
        for i, old in enumerate(old_objects):
            if sub[key][i].get("points") != old.get("points"):
                raise RuntimeError(f"polygon geometry changed: {key}/{i}")
            if key not in color_keys and sub[key][i] != old:
                raise RuntimeError(f"non-color output changed: {key}/{i}")
    got = sum(obj.get("label") == "hotspot" for key in color_keys for obj in sub[key])
    if got != target:
        raise RuntimeError(f"output hotspot quota mismatch: {got} != {target}")

    SUB_OUT.write_text(json.dumps(sub, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                       encoding="utf-8")
    pred_rows = [{
        "image": key,
        "base_object_index": int(base_i),
        "claude_mix_score": float(claude[j]),
        "incumbent_rank": float(incumbent_rank[j]),
        "pairwise_loss_probability": float(new_model[j]),
        "pairwise_loss_rank": float(pairwise_rank[j]),
        "combined_rank": float(combined[j]),
    } for j, (key, base_i) in enumerate(inc_keys)]
    PRED_OUT.write_text(json.dumps(pred_rows, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                        encoding="utf-8")
    summary = {
        "candidate": str(SUB_OUT),
        "base_submission": str(BASE),
        "current_verified_AIDEA_best": 0.8731723,
        "candidate_AIDEA_score": None,
        "model": ARCH,
        "final_model_seeds": list(SEEDS),
        "blend": {"incumbent_rank": 1.0 - NEW_WEIGHT, "pairwise_loss_rank": NEW_WEIGHT},
        "protected_claude_rank_core": protect,
        "reorder_pool": min(POOL, len(inc_keys)),
        "test_color_images": len(color_images),
        "test_color_panels_detected": raw_panels,
        "test_color_panels_scored": len(pairwise_scores),
        "base_color_hotspots": target,
        "candidate_color_hotspots": got,
        "color_label_changes_vs_verified_best": changes,
        "non_color_predictions_and_all_geometry_preserved": True,
        "oof_reference": {"pairwise_bceckpt_oof_quota_tp": [406],
                          "incumbent_quota_tp": 403, "quota": 1312,
                          "test_protected_core": PROTECT,
                          "checkpoint_policy": "minimum inner BCE; selected epochs 9/1/1 in nested seed 51, median 1 for final models",
                          "caveat": "OOF default core-share settings do not exactly match test-time protected core 850; AIDEA score is required"},
        "leaderboard_score": None,
        "source_tree_read_only": str(SOURCE),
    }
    BUILD_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
