"""Build a protected incumbent candidate using same-image thermal peer residuals."""
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
BASE = RESULTS / "submission_pv_palette_dg_protected790_pool1400.json"
OLD_PRED = RESULTS / "preds_test_pv_palette_incumbent_oldmodel.json"
CTX_PRED = RESULTS / "preds_test_pv_palette_context_a010.json"
RAW_PRED = WORK / "preds_test_tta.json"
POLY_PRED = WORK / "preds_test_v2b.json"
sys.path.insert(0, str(WORK))
import hotspot_cls as H

CONTEXT_WEIGHT = 0.10
PEER_WEIGHT = 0.05
PROTECTED_CORE = 790
POOL_SIZE = 1400


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def iou(a, b):
    try:
        A, B = Polygon(a), Polygon(b)
        if not A.is_valid:
            A = A.buffer(0)
        if not B.is_valid:
            B = B.buffer(0)
        u = A.union(B).area
        return A.intersection(B).area / u if u > 0 else 0.0
    except Exception:
        return 0.0


def assign(a, b, threshold=0.65):
    if not a or not b:
        return {}
    mat = np.asarray([[iou(x, y) for y in b] for x in a], dtype=np.float32)
    r, c = linear_sum_assignment(-mat)
    return {int(i): int(j) for i, j in zip(r, c) if mat[i, j] >= threshold}


def hot_peak(crop):
    g = np.asarray(crop[2, 4:-4, 4:-4], dtype=np.float32).ravel()
    q50, q995 = np.quantile(g, [0.5, 0.995])
    return float((q995 - q50) / (g.std() + 1e-5))


def peer_residual(peaks, centers, short_sides):
    n = len(peaks)
    out = np.zeros(n, dtype=np.float64)
    if n < 2:
        return out
    C = np.asarray(centers, dtype=np.float64)
    S = max(float(np.median(short_sides)), 1.0)
    dist = np.linalg.norm(C[:, None, :] - C[None, :, :], axis=-1) / S
    np.fill_diagonal(dist, np.inf)
    k = min(8, n - 1)
    nn = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
    for i in range(n):
        out[i] = peaks[i] - float(np.median(peaks[nn[i]]))
    return out


def main():
    H.set_crop(64, 96)
    H.set_margin(0)
    original = json.loads(BASE.read_text(encoding="utf-8"))
    old_rows = json.loads(OLD_PRED.read_text(encoding="utf-8"))
    ctx_rows = json.loads(CTX_PRED.read_text(encoding="utf-8"))
    raw = json.loads(RAW_PRED.read_text(encoding="utf-8"))
    polygons = json.loads(POLY_PRED.read_text(encoding="utf-8"))
    reasons = json.loads((WORK / "reasons_TC.json").read_text(encoding="utf-8"))

    old_keys = [(r["image"], int(r["base_object_index"])) for r in old_rows]
    ctx_keys = [(r["image"], int(r["base_object_index"])) for r in ctx_rows]
    if old_keys != ctx_keys or len(set(old_keys)) != len(old_keys) or len(old_keys) != 16336:
        raise RuntimeError("incumbent/context test rows do not align on 16,336 color panels")
    claude = np.asarray([r["claude_mix_score"] for r in old_rows], dtype=np.float64)
    old_palette = np.asarray([r["palette_dg_probability"] for r in old_rows], dtype=np.float64)
    context = np.asarray([r["palette_dg_probability"] for r in ctx_rows], dtype=np.float64)
    claude_rank = rank01(claude)
    incumbent_rank = rank01(0.75 * claude_rank + 0.25 * rank01(old_palette))
    context_rank = rank01(context)
    index = {key: j for j, key in enumerate(old_keys)}

    peer_raw = np.full(len(old_keys), np.nan, dtype=np.float64)
    color_images = sorted({k for k, _ in old_keys})
    if len(color_images) != 200:
        raise RuntimeError(f"expected 200 color images, got {len(color_images)}")
    unmatched = 0
    for image_no, key in enumerate(color_images, 1):
        if key not in original or key not in raw or key not in polygons:
            raise RuntimeError(f"missing test image prediction: {key}")
        color = [(ri, obj) for ri, obj in enumerate(raw[key])
                 if obj.get("color", False) and "hot" in obj and len(obj.get("points", [])) >= 3]
        base_objs = original[key]
        base_ix = [i for i, obj in enumerate(base_objs) if obj.get("label") in ("solar_panel", "hotspot")]
        p_objs = polygons[key]
        raw_to_poly = assign([obj["points"] for _, obj in color], [obj["points_v2"] for obj in p_objs])
        base_to_poly = assign([base_objs[i]["points"] for i in base_ix], [obj["points_v2"] for obj in p_objs])
        poly_to_raw = {p: color[r][0] for r, p in raw_to_poly.items()}
        poly_to_base = {p: base_ix[b] for b, p in base_to_poly.items()}
        base_to_raw = {bi: poly_to_raw[p] for p, bi in poly_to_base.items() if p in poly_to_raw}
        expected = {i for (k, i) in old_keys if k == key}
        if expected != set(base_to_raw):
            raise RuntimeError(f"color-panel polygon alignment mismatch at {key}")
        unmatched += len(base_ix) - len(base_to_raw)

        gray_path = SOURCE / "9_30_test_set" / Path(*key.split("/"))
        gray = H.read_gray(str(gray_path))
        raw_polygons = [raw[key][raw_i]["points"] for raw_i in base_to_raw.values()]
        med, std = H.image_stats(gray, raw_polygons)
        geo, raw_scores, row_indices = [], [], []
        for base_i, raw_i in base_to_raw.items():
            obj = raw[key][raw_i]
            pts = np.asarray(obj["points"], dtype=np.float32)
            (cx, cy), (w, h), _ = cv2.minAreaRect(pts)
            geo.append((np.asarray([cx, cy], dtype=np.float64), float(max(1.0, min(w, h)))))
            j = index[(key, base_i)]
            row_indices.append(j)
            x = H.make_input(gray, obj["points"], med, std)
            raw_scores.append(hot_peak(x))
        if row_indices:
            peaks = np.asarray(raw_scores, dtype=np.float64)
            centers = [z[0] for z in geo]
            sides = [z[1] for z in geo]
            peer_raw[row_indices] = peer_residual(peaks, centers, sides)
        if image_no % 40 == 0:
            print(f"peer features {image_no}/200; aligned {np.isfinite(peer_raw).sum()}/{len(old_keys)}", flush=True)

    if not np.isfinite(peer_raw).all():
        raise RuntimeError(f"peer features cover {np.isfinite(peer_raw).sum()}/{len(old_keys)} rows")
    peer_rank = rank01(peer_raw)
    combined = (1 - CONTEXT_WEIGHT - PEER_WEIGHT) * incumbent_rank + CONTEXT_WEIGHT * context_rank + PEER_WEIGHT * peer_rank

    scored_keys = set(old_keys)
    original_hot = {(k, i) for k in color_images for i, obj in enumerate(original[k]) if obj.get("label") == "hotspot"}
    quota = len(original_hot)
    if quota != 900:
        raise RuntimeError(f"base submission has {quota} color hotspots, expected 900")
    fixed = original_hot - scored_keys
    remaining = quota - len(fixed)
    if remaining < PROTECTED_CORE:
        raise RuntimeError("fixed hotspots exceed protected core")
    core_order = np.argsort(-claude_rank, kind="stable")
    protected = {old_keys[j] for j in core_order[:PROTECTED_CORE]}
    pool = core_order[PROTECTED_CORE:POOL_SIZE]
    extra = remaining - len(protected)
    if extra < 0 or extra > len(pool):
        raise RuntimeError(f"cannot fill protected pool: extra={extra}, pool={len(pool)}")
    selected = fixed | protected
    selected.update(old_keys[j] for j in pool[np.argsort(-combined[pool], kind="stable")[:extra]])
    if len(selected) != quota:
        raise RuntimeError(f"selected {len(selected)} hotspots; expected {quota}")

    sub = copy.deepcopy(original)
    changes = 0
    for key in color_images:
        eo_key = key.replace("/IR/", "/EO/")
        reason = reasons["hotspot_eo_crack" if any(o.get("label") == "crack" for o in sub.get(eo_key, [])) else "hotspot_eo_ok"]
        for i, obj in enumerate(sub[key]):
            if (key, i) not in index:
                continue
            label = "hotspot" if (key, i) in selected else "solar_panel"
            if obj.get("label") != label:
                changes += 1
            obj["label"] = label
            if label == "hotspot":
                obj["reason"] = reason
            else:
                obj.pop("reason", None)

    if list(sub) != list(original):
        raise RuntimeError("submission image keys/order changed")
    for key, old_objs in original.items():
        if len(sub[key]) != len(old_objs):
            raise RuntimeError(f"object count changed for {key}")
        for i, old in enumerate(old_objs):
            if sub[key][i].get("points") != old.get("points"):
                raise RuntimeError(f"polygon geometry changed for {key}/{i}")
            if key not in set(color_images) and sub[key][i] != old:
                raise RuntimeError(f"non-color object changed for {key}/{i}")

    candidate = RESULTS / "submission_pv_palette_peer_residual_c010_p005_protected790_pool1400.json"
    pred_out = RESULTS / "preds_test_pv_palette_peer_residual_c010_p005.json"
    summary_out = RESULTS / "pv_palette_peer_residual_c010_p005_build.json"
    candidate.write_text(json.dumps(sub, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    pred_out.write_text(json.dumps([
        {"image": key, "base_object_index": int(i), "incumbent_rank": float(incumbent_rank[j]),
         "context_rank": float(context_rank[j]), "neighbor_peak_residual": float(peer_raw[j]),
         "neighbor_rank": float(peer_rank[j]), "combined_rank": float(combined[j])}
        for j, (key, i) in enumerate(old_keys)
    ], ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    summary = {
        "candidate": str(candidate), "base_submission": str(BASE),
        "weights": {"incumbent": 0.85, "context_dg": CONTEXT_WEIGHT, "same_image_neighbor_peak_residual": PEER_WEIGHT},
        "protected_core": PROTECTED_CORE, "pool": POOL_SIZE,
        "color_images": len(color_images), "scored_color_panels": len(old_keys),
        "unmatched_fixed_hotspots": len(fixed), "unmatched_color_objects": unmatched,
        "color_hotspot_quota": len(selected), "changed_label_values_vs_protected790": changes,
        "geometry_and_non_color_predictions_preserved": True,
        "validation": "group-held-out fixed-quota OOF: 423/1312 vs incumbent 403/1312; gain is from fold 1; leaderboard unknown",
    }
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
