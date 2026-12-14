"""Build a protected incumbent candidate with small context/thermal residuals."""
import copy
import json
import sys
from pathlib import Path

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
THERMAL_WEIGHT = 0.10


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
    if old_keys != ctx_keys or len(set(old_keys)) != len(old_keys):
        raise RuntimeError("old/context test scores do not align one-to-one")
    if len(old_keys) != 16336:
        raise RuntimeError(f"expected 16,336 scored color panels, got {len(old_keys)}")
    claude = np.asarray([r["claude_mix_score"] for r in old_rows], dtype=np.float64)
    old_palette = np.asarray([r["palette_dg_probability"] for r in old_rows], dtype=np.float64)
    context = np.asarray([r["palette_dg_probability"] for r in ctx_rows], dtype=np.float64)
    claude_rank = rank01(claude)
    incumbent_rank = rank01(0.75 * claude_rank + 0.25 * rank01(old_palette))
    context_rank = rank01(context)

    raw_index = {}
    thermal_by_key = {}
    color_keys = sorted({k for k, _ in old_keys})
    if len(color_keys) != 200:
        raise RuntimeError(f"expected 200 color IR images, got {len(color_keys)}")
    for n, key in enumerate(color_keys, 1):
        if key not in original or key not in raw or key not in polygons:
            raise RuntimeError(f"missing aligned test data for {key}")
        raw_color = [(i, o) for i, o in enumerate(raw[key])
                     if o.get("color", False) and "hot" in o and len(o.get("points", [])) >= 3]
        p_objs = polygons[key]
        base_objects = original[key]
        base_ix = [i for i, o in enumerate(base_objects) if o.get("label") in ("solar_panel", "hotspot")]
        raw_to_poly = assign([o["points"] for _, o in raw_color], [o["points_v2"] for o in p_objs])
        base_to_poly = assign([base_objects[i]["points"] for i in base_ix], [o["points_v2"] for o in p_objs])
        poly_to_raw = {p: raw_color[r][0] for r, p in raw_to_poly.items()}
        poly_to_base = {p: base_ix[b] for b, p in base_to_poly.items()}
        base_to_raw = {bi: poly_to_raw[p] for p, bi in poly_to_base.items() if p in poly_to_raw}

        score_indices = [j for j, (k, _) in enumerate(old_keys) if k == key]
        expected = {int(old_keys[j][1]) for j in score_indices}
        if expected != set(base_to_raw):
            missing = len(expected - set(base_to_raw))
            extra = len(set(base_to_raw) - expected)
            raise RuntimeError(f"raw/base geometry alignment changed for {key}: missing={missing} extra={extra}")

        gray_path = SOURCE / "9_30_test_set" / Path(*key.split("/"))
        gray = H.read_gray(str(gray_path))
        raw_polys = [raw[key][ri]["points"] for ri in base_to_raw.values()]
        med, std = H.image_stats(gray, raw_polys)
        vals = {}
        for base_i, raw_i in base_to_raw.items():
            x = H.make_input(gray, raw[key][raw_i]["points"], med, std)
            vals[base_i] = hot_peak(x)
        for j in score_indices:
            thermal_by_key[old_keys[j]] = vals[int(old_keys[j][1])]
        if n % 40 == 0:
            print(f"thermal features: {n}/{len(color_keys)} images, {len(thermal_by_key)}/{len(old_keys)} panels", flush=True)

    if len(thermal_by_key) != len(old_keys):
        raise RuntimeError(f"thermal feature coverage {len(thermal_by_key)}/{len(old_keys)}")
    thermal_raw = np.asarray([thermal_by_key[k] for k in old_keys], dtype=np.float64)
    thermal_rank = rank01(thermal_raw)
    combined = ((1 - CONTEXT_WEIGHT - THERMAL_WEIGHT) * incumbent_rank
                + CONTEXT_WEIGHT * context_rank + THERMAL_WEIGHT * thermal_rank)
    score = dict(zip(old_keys, combined.tolist()))

    color_key_set = set(color_keys)
    candidate_set = set(old_keys)
    original_hot = {(k, i) for k in color_keys for i, o in enumerate(original[k]) if o.get("label") == "hotspot"}
    target = len(original_hot)
    if target != 900:
        raise RuntimeError(f"unexpected base color hotspot count: {target}")
    fixed = original_hot - candidate_set
    remaining = target - len(fixed)
    if remaining < 790:
        raise RuntimeError("fixed hotspots exceed protected core")

    order = np.argsort(-claude_rank, kind="stable")
    protected = set(old_keys[j] for j in order[:790])
    available = order[790:1400]
    extra = remaining - len(protected)
    if extra < 0 or extra > len(available):
        raise RuntimeError(f"cannot fill quota: remaining={remaining}, pool={len(available)}")
    selected = fixed | protected
    selected.update(old_keys[j] for j in available[np.argsort(-combined[available], kind="stable")[:extra]])
    if len(selected) != target:
        raise RuntimeError(f"selected {len(selected)} hotspots, expected {target}")

    sub = copy.deepcopy(original)
    changes = reason_changes = 0
    for key in color_keys:
        eo_key = key.replace("/IR/", "/EO/")
        reason = reasons["hotspot_eo_crack" if any(o.get("label") == "crack" for o in sub.get(eo_key, [])) else "hotspot_eo_ok"]
        for i, obj in enumerate(sub[key]):
            pair = (key, i)
            if pair not in score:
                continue
            label = "hotspot" if pair in selected else "solar_panel"
            if obj.get("label") != label:
                changes += 1
            obj["label"] = label
            if label == "hotspot":
                if obj.get("reason") != reason:
                    reason_changes += 1
                obj["reason"] = reason
            else:
                if "reason" in obj:
                    reason_changes += 1
                obj.pop("reason", None)

    if list(sub) != list(original):
        raise RuntimeError("submission image keys/order changed")
    for key, objects in original.items():
        if len(sub[key]) != len(objects):
            raise RuntimeError(f"object count changed: {key}")
        for i, old in enumerate(objects):
            if sub[key][i].get("points") != old.get("points"):
                raise RuntimeError(f"polygon geometry changed: {key}/{i}")
            if key not in color_key_set and sub[key][i] != old:
                raise RuntimeError(f"non-color prediction changed: {key}/{i}")

    candidate = RESULTS / "submission_pv_palette_context_thermal_residual_c010_t010_protected790_pool1400.json"
    pred_out = RESULTS / "preds_test_pv_palette_context_thermal_residual_c010_t010.json"
    summary_out = RESULTS / "pv_palette_context_thermal_residual_c010_t010_build.json"
    candidate.write_text(json.dumps(sub, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    pred_out.write_text(json.dumps([
        {"image": key, "base_object_index": int(i), "incumbent_rank": float(incumbent_rank[j]),
         "context_rank": float(context_rank[j]), "thermal_rank": float(thermal_rank[j]),
         "thermal_score": float(thermal_raw[j]), "combined_rank": float(combined[j])}
        for j, (key, i) in enumerate(old_keys)
    ], ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    summary = {
        "candidate": str(candidate), "base_submission": str(BASE),
        "incumbent_rank_weights": {"claude_mix": 0.75, "palette_dg": 0.25},
        "residual_weights": {"context_dg": CONTEXT_WEIGHT, "panel_thermal_peak": THERMAL_WEIGHT},
        "protected_core": 790, "rank_pool": 1400,
        "color_images": len(color_keys), "scored_color_panels": len(old_keys),
        "fixed_unmatched_hotspots": len(fixed), "color_hotspots": len(selected),
        "json_label_values_changed_vs_protected790": changes,
        "reason_values_changed": reason_changes,
        "geometry_and_non_color_predictions_preserved": True,
        "validation": "group-held-out fixed-quota OOF: 423/1312 vs incumbent 403/1312; gain is entirely in held-out G04 fold, so leaderboard result is unknown",
    }
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
