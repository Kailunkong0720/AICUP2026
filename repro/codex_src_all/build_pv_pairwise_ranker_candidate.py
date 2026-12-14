"""Build a protected candidate using a group-trained within-image pairwise ranker."""
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.optimize import linear_sum_assignment

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
sys.path.insert(0, str(WORK))
import hotspot_cls as H

from eval_pv_group_crossfit_stack_oof import load_features, rank01
from eval_pv_pairwise_group_ranker_oof import make_pairs
from eval_pv_thermal_peer_oof import per_image_peer_features
from eval_pv_palette_color_cues_oof import get_masked_pixels


BASE = RESULTS / "submission_pv_palette_dg_protected790_pool1400.json"
OLD_PRED = RESULTS / "preds_test_pv_palette_incumbent_oldmodel.json"
CTX_PRED = RESULTS / "preds_test_pv_palette_context_a010.json"
RAW_PRED = WORK / "preds_test_tta.json"
POLY_PRED = WORK / "preds_test_v2b.json"
PAIR_C = 0.3
PAIR_SEEDS = (11, 29, 47)
PAIR_BLEND = 0.25
PROTECTED_CORE = 790
POOL_SIZE = 2000


def read_bgr(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def color_features(image, polygon):
    pixels = get_masked_pixels(image, polygon)
    if pixels is None:
        return 0.0
    hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = hsv.T.astype(np.float32)
    return float(((v >= 245) & (s <= 140)).mean())


def polygon_center_short(points):
    rect = cv2.minAreaRect(np.asarray(points, dtype=np.float32))
    return np.asarray(rect[0], dtype=np.float64), float(max(1.0, min(rect[1])))


def polygon_iou(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1, 2)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 2)
    area_a = abs(float(cv2.contourArea(a)))
    area_b = abs(float(cv2.contourArea(b)))
    if area_a <= 0 or area_b <= 0:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(a, b)
    except cv2.error:
        return 0.0
    union = area_a + area_b - float(inter)
    return float(inter) / union if union > 0 else 0.0


def assign(a, b, threshold=0.65):
    if not a or not b:
        return {}
    matrix = np.asarray([[polygon_iou(x, y) for y in b] for x in a], dtype=np.float32)
    rows, cols = linear_sum_assignment(-matrix)
    return {int(i): int(j) for i, j in zip(rows, cols) if matrix[i, j] >= threshold}


def main():
    H.set_crop(64, 96)
    H.set_margin(0)
    original = json.loads(BASE.read_text(encoding="utf-8"))
    peer_submission = json.loads((RESULTS / "submission_pv_palette_peer_residual_c010_p005_protected790_pool1400.json").read_text(encoding="utf-8"))
    old_rows = json.loads(OLD_PRED.read_text(encoding="utf-8"))
    context_rows = json.loads(CTX_PRED.read_text(encoding="utf-8"))
    raw = json.loads(RAW_PRED.read_text(encoding="utf-8"))
    polygons = json.loads(POLY_PRED.read_text(encoding="utf-8"))
    reasons = json.loads((WORK / "reasons_TC.json").read_text(encoding="utf-8"))

    keys = [(r["image"], int(r["base_object_index"])) for r in old_rows]
    context_keys = [(r["image"], int(r["base_object_index"])) for r in context_rows]
    if keys != context_keys or len(keys) != 16336 or len(set(keys)) != len(keys):
        raise RuntimeError("incumbent/context test panel rows are not aligned")
    index = {key: j for j, key in enumerate(keys)}
    n = len(keys)
    claude_test = np.asarray([r["claude_mix_score"] for r in old_rows], dtype=np.float64)
    old_palette = np.asarray([r["palette_dg_probability"] for r in old_rows], dtype=np.float64)
    claude_rank_test = rank01(claude_test)
    inc_test = rank01(0.75*claude_rank_test + 0.25*rank01(old_palette))
    ctx_test = rank01(np.asarray([r["palette_dg_probability"] for r in context_rows], dtype=np.float64))
    peak_raw = np.full(n, np.nan, dtype=np.float64)
    peer_raw = np.full(n, np.nan, dtype=np.float64)
    robust_raw = np.full(n, np.nan, dtype=np.float64)
    percentile_raw = np.full(n, np.nan, dtype=np.float64)
    size_raw = np.full(n, np.nan, dtype=np.float64)
    bright_raw = np.full(n, np.nan, dtype=np.float64)

    color_images = sorted({k for k, _ in keys})
    if len(color_images) != 200:
        raise RuntimeError(f"expected 200 scored IR images, got {len(color_images)}")
    for image_no, key in enumerate(color_images, 1):
        if key not in original or key not in raw or key not in polygons:
            raise RuntimeError(f"missing aligned test object predictions for {key}")
        color_objects = [(ri, obj) for ri, obj in enumerate(raw[key])
                         if obj.get("color", False) and "hot" in obj and len(obj.get("points", [])) >= 3]
        base_objects = original[key]
        base_ix = [i for i, obj in enumerate(base_objects) if obj.get("label") in ("solar_panel", "hotspot")]
        poly_objects = polygons[key]
        raw_to_poly = assign([obj["points"] for _, obj in color_objects], [obj["points_v2"] for obj in poly_objects])
        base_to_poly = assign([base_objects[i]["points"] for i in base_ix], [obj["points_v2"] for obj in poly_objects])
        poly_to_raw = {p: color_objects[r][0] for r, p in raw_to_poly.items()}
        poly_to_base = {p: base_ix[b] for b, p in base_to_poly.items()}
        base_to_raw = {bi: poly_to_raw[p] for p, bi in poly_to_base.items() if p in poly_to_raw}
        expected = {i for (k, i) in keys if k == key}
        if expected != set(base_to_raw):
            raise RuntimeError(f"color-panel polygon alignment mismatch at {key}")

        image_path = SOURCE / "9_30_test_set" / Path(*key.split("/"))
        bgr = read_bgr(image_path)
        gray = H.read_gray(str(image_path))
        row_indices, peaks, centers, shorts, brights = [], [], [], [], []
        raw_polys = [raw[key][ri]["points"] for ri in base_to_raw.values()]
        med, std = H.image_stats(gray, raw_polys)
        for base_i, raw_i in base_to_raw.items():
            obj = raw[key][raw_i]
            pts = obj["points"]
            center, short = polygon_center_short(pts)
            row = index[(key, base_i)]
            inp = H.make_input(gray, pts, med, std)
            g = np.asarray(inp[2, 4:-4, 4:-4], dtype=np.float32).ravel()
            peak = float((np.quantile(g, 0.995) - np.quantile(g, 0.5)) / (g.std() + 1e-5))
            row_indices.append(row)
            peaks.append(peak)
            centers.append(center)
            shorts.append(short)
            brights.append(color_features(bgr, pts))
        residual, robust_z, local_pct = per_image_peer_features(np.asarray(peaks), centers, shorts)
        for j, row in enumerate(row_indices):
            peak_raw[row] = peaks[j]
            peer_raw[row] = residual[j]
            robust_raw[row] = robust_z[j]
            percentile_raw[row] = local_pct[j]
            size_raw[row] = shorts[j]
            bright_raw[row] = brights[j]
        if image_no % 40 == 0:
            print(f"test features {image_no}/200", flush=True)

    feature_raw = {
        "incumbent": inc_test,
        "context": ctx_test,
        "peer_residual": peer_raw,
        "peer_robust_z": robust_raw,
        "peer_percentile": percentile_raw,
        "thermal_peak": peak_raw,
        "bright_neutral": bright_raw,
        "size": np.log1p(size_raw),
    }
    if any(not np.isfinite(v).all() for v in feature_raw.values()):
        raise RuntimeError("test feature coverage is incomplete")
    feature_order = ["incumbent", "context", "peer_residual", "peer_robust_z", "peer_percentile", "thermal_peak", "bright_neutral", "size"]
    X_test = np.column_stack([rank01(feature_raw[name]) for name in feature_order])

    y_train, folds_train, X_all, feature_names, guard_train, incumbent_train, peer_context_train = load_features()
    train_ids = np.load(RESULTS / "pv_size_conditional_rank_oof_features.npz", allow_pickle=False)["ids"].astype(str)
    feature_ix = [feature_names.index(name) for name in feature_order]
    X_train = X_all[:, feature_ix]
    pair_models = []
    for seed in PAIR_SEEDS:
        pair_X, pair_y, pair_w, image_count = make_pairs(
            X_train, y_train, folds_train, train_ids, np.ones(len(y_train), dtype=bool),
            peer_context_train, seed, 16, 16)
        model = LogisticRegression(C=PAIR_C, max_iter=300, fit_intercept=False)
        model.fit(pair_X, pair_y, sample_weight=pair_w)
        pair_models.append(model)
        print(json.dumps({"pair_seed": seed, "pair_count": len(pair_y), "training_images": image_count}, ensure_ascii=False), flush=True)

    pair_test_ranks = np.column_stack([rank01(X_test @ model.coef_.reshape(-1)) for model in pair_models]).mean(axis=1)
    pair_test_rank = rank01(pair_test_ranks)
    peer_rows = json.loads((RESULTS / "preds_test_pv_palette_peer_residual_c010_p005.json").read_text(encoding="utf-8"))
    if [(r["image"], int(r["base_object_index"])) for r in peer_rows] != keys:
        raise RuntimeError("peer-context test scores are not aligned with incumbent rows")
    peer_context_test = np.asarray([r["combined_rank"] for r in peer_rows], dtype=np.float64)
    combined = (1-PAIR_BLEND)*peer_context_test + PAIR_BLEND*pair_test_rank

    quota_hot = {(key, i) for key in color_images for i, obj in enumerate(original[key]) if obj.get("label") == "hotspot"}
    quota = len(quota_hot)
    if quota != 900:
        raise RuntimeError(f"expected 900 color hotspots in base submission, found {quota}")
    fixed = quota_hot - set(keys)
    protected_n = quota - len(fixed)
    if protected_n < PROTECTED_CORE:
        raise RuntimeError("fixed unmatched hotspots exceed protected-core capacity")
    guard_order = np.argsort(-claude_rank_test, kind="stable")
    protected = {keys[j] for j in guard_order[:PROTECTED_CORE]}
    pool = guard_order[PROTECTED_CORE:POOL_SIZE]
    extra = protected_n - len(protected)
    selected = fixed | protected
    selected.update(keys[j] for j in pool[np.argsort(-combined[pool], kind="stable")[:extra]])
    if len(selected) != quota:
        raise RuntimeError(f"selected {len(selected)} hotspots; expected {quota}")

    sub = copy.deepcopy(original)
    changed = 0
    for key in color_images:
        eo_key = key.replace("/IR/", "/EO/")
        reason = reasons["hotspot_eo_crack" if any(o.get("label") == "crack" for o in sub.get(eo_key, [])) else "hotspot_eo_ok"]
        for i, obj in enumerate(sub[key]):
            if (key, i) not in index:
                continue
            label = "hotspot" if (key, i) in selected else "solar_panel"
            if obj.get("label") != label:
                changed += 1
            obj["label"] = label
            if label == "hotspot":
                obj["reason"] = reason
            else:
                obj.pop("reason", None)
    if list(sub) != list(original):
        raise RuntimeError("submission key order changed")
    for key, objects in original.items():
        if len(sub[key]) != len(objects):
            raise RuntimeError(f"object count changed at {key}")
        for i, obj in enumerate(objects):
            if sub[key][i].get("points") != obj.get("points"):
                raise RuntimeError(f"polygon changed at {key}/{i}")
            if key not in color_images and sub[key][i] != obj:
                raise RuntimeError(f"non-color prediction changed at {key}/{i}")

    candidate = RESULTS / "submission_pv_palette_pairwise_ranker_c030_b025_protected790_pool2000.json"
    pred_path = RESULTS / "preds_test_pv_palette_pairwise_ranker_c030_b025_pool2000.json"
    summary_path = RESULTS / "pv_palette_pairwise_ranker_c030_b025_pool2000_build.json"
    candidate.write_text(json.dumps(sub, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    pred_path.write_text(json.dumps([
        {"image": key, "base_object_index": int(base_i),
         "peer_context_rank": float(peer_context_test[j]), "pairwise_rank": float(pair_test_rank[j]),
         "combined_rank": float(combined[j]), "size_short_side": float(size_raw[j])}
        for j, (key, base_i) in enumerate(keys)
    ], ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    summary = {
        "candidate": str(candidate), "base_submission": str(BASE),
        "pairwise_method": "C=0.3, 3 random seeds, positive-vs-negative pairs from the same image; 16 hard + 16 random negatives per positive; model trained on all group-held-out OOF feature rows",
        "weights": {"peer_context_reference": 1-PAIR_BLEND, "pairwise_ranker": PAIR_BLEND},
        "protected_core": PROTECTED_CORE, "pool": POOL_SIZE,
        "scored_color_panels": len(keys), "color_images": len(color_images),
        "color_hotspot_quota": len(selected), "changed_label_values_vs_protected790": changed,
        "changed_label_values_vs_peer_context_pool1400_candidate": sum(
            1 for key in color_images for i, obj in enumerate(sub[key])
            if (key, i) in index and obj.get("label") != peer_submission[key][i].get("label")),
        "geometry_and_non_color_predictions_preserved": True,
        "crossfit_oof": "434/1312 at 25% pairwise blend and pool=2000; fold TP 190/206/38 versus 426/1312 for peer-context at the same pool and 403/1312 for incumbent; quota gain remains concentrated in fold 1",
        "leaderboard_score": None,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
