"""Build one 17-swap candidate using high-similarity test-frame max pooling.

For each color-IR panel, match the nearest panel from another test frame using
centered normalized raw thermal crops. If cosine >= 0.95, replace its pairwise
rank by the maximum of its own rank and its matched panel's rank. All other
score components and the protected-core/pool/quota/17-swap policy are fixed.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
RAW_IN = WORK / "preds_test_tta.json"
POLY_IN = WORK / "preds_test_v2b.json"
BASE = RESULTS / "submission_pv_palette_dg_protected790_pool1400.json"
SOURCE_FULL = RESULTS / "submission_pv_palette_pairwise_bceckpt_c005_protected790_pool1400.json"
BEST = RESULTS / "submission_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json"
PRED_IN = RESULTS / "preds_test_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json"
REASONS_IN = WORK / "reasons_TC.json"
OUT = RESULTS / "submission_pv_pairwise_bceckpt_a0257_rawcrop_maxpool095_top17swaps_protected790_pool1400.json"
PRED_OUT = RESULTS / "preds_test_pv_pairwise_bceckpt_a0257_rawcrop_maxpool095.json"
SUMMARY = RESULTS / "pv_pairwise_bceckpt_a0257_rawcrop_maxpool095_build.json"

THRESHOLD = 0.95
WEIGHT = 0.257
PROTECT = 790
POOL = 1400
KEEP_SWAPS = 17
EXPECTED_ROWS = 16336
EXPECTED_COLOR_HOTSPOTS = 900

sys.path.insert(0, str(WORK))
sys.path.insert(0, str(ROOT / "src"))
import hotspot_cls as H  # noqa: E402
from build_pv_pairwise_seed_consensus_candidate import assign  # noqa: E402
from eval_pv_raw_panel_retrieval_oof_and_test import cuda_top1, fingerprints  # noqa: E402


def build_selection(base: dict, keys: list[tuple[str, int]], guard: np.ndarray,
                    combined: np.ndarray) -> tuple[dict, int]:
    color_images = {image for image, _ in keys}
    old_hotspots = {(image, i) for image in color_images for i, obj in enumerate(base[image])
                    if obj.get("label") == "hotspot"}
    key_set = set(keys)
    fixed_unmatched = old_hotspots - key_set
    remaining = len(old_hotspots) - len(fixed_unmatched)
    protect = min(PROTECT, remaining, len(keys))
    order = sorted(range(len(keys)), key=lambda i: (-guard[i], i))
    protected = {keys[i] for i in order[:protect]}
    pool_order = order[:min(POOL, len(keys))]
    available = pool_order[protect:]
    extra = remaining - len(protected)
    if extra < 0 or extra > len(available):
        raise RuntimeError("candidate pool cannot fill the base hotspot quota")
    key_index = {key: i for i, key in enumerate(keys)}
    selected = set(fixed_unmatched) | protected
    if extra:
        selected.update(keys[i] for i in sorted(available, key=lambda i: (-combined[i], i))[:extra])

    additions = [key for key in keys
                 if key not in old_hotspots and key in selected]
    removals = [key for key in keys
                if key in old_hotspots and key not in selected]
    additions = sorted(additions, key=lambda key: (-combined[key_index[key]], key_index[key]))
    removals = sorted(removals, key=lambda key: (combined[key_index[key]], key_index[key]))
    if len(additions) != len(removals) or len(additions) < KEEP_SWAPS:
        raise RuntimeError("candidate does not support the fixed partial-swap policy")

    out = copy.deepcopy(base)
    full_source = json.loads(SOURCE_FULL.read_text(encoding="utf-8"))
    for image, i in additions[:KEEP_SWAPS]:
        out[image][i]["label"] = "hotspot"
        source_obj = full_source[image][i]
        if "reason" in source_obj:
            out[image][i]["reason"] = source_obj["reason"]
    for image, i in removals[:KEEP_SWAPS]:
        out[image][i]["label"] = "solar_panel"
        out[image][i].pop("reason", None)
    return out, len(additions)


def main() -> None:
    H.set_crop(64, 96)
    H.set_margin(0)
    raw = json.loads(RAW_IN.read_text(encoding="utf-8"))
    poly = json.loads(POLY_IN.read_text(encoding="utf-8"))
    base = json.loads(BASE.read_text(encoding="utf-8"))
    best = json.loads(BEST.read_text(encoding="utf-8"))
    pred_rows = json.loads(PRED_IN.read_text(encoding="utf-8"))
    reasons = json.loads(REASONS_IN.read_text(encoding="utf-8"))
    keys = [(row["image"], int(row["base_object_index"])) for row in pred_rows]
    if len(keys) != EXPECTED_ROWS or len(set(keys)) != len(keys):
        raise RuntimeError("existing test score rows do not match expected unique panel keys")
    key_index = {key: i for i, key in enumerate(keys)}
    base_scores = np.asarray([row["combined_rank"] for row in pred_rows], np.float64)
    incumbent = np.asarray([row["incumbent_rank"] for row in pred_rows], np.float64)
    claude = np.asarray([row["claude_mix_score"] for row in pred_rows], np.float64)
    claude_order = sorted(range(len(claude)), key=lambda i: (claude[i], i))
    guard = np.empty(len(claude), np.float64)
    for rank, index in enumerate(claude_order):
        guard[index] = rank / max(len(claude) - 1, 1)
    pair_rank = np.asarray([row["pairwise_loss_rank"] for row in pred_rows], np.float64)
    recomposed = (1 - WEIGHT) * incumbent + WEIGHT * pair_rank
    if not np.allclose(base_scores, recomposed, atol=2e-6, rtol=0):
        raise RuntimeError("saved combined ranks do not match the known alpha-0.257 blend")

    crop_by_key: dict[tuple[str, int], np.ndarray] = {}
    raw_color_rows = 0
    for image, objects in raw.items():
        if "/IR/" not in image or image not in poly or image not in base:
            continue
        color = [(i, obj) for i, obj in enumerate(objects)
                 if obj.get("color", False) and len(obj.get("points", [])) >= 3]
        if not color:
            continue
        image_path = SOURCE / "9_30_test_set" / Path(*image.split("/"))
        gray = H.read_gray(str(image_path))
        polygons = [obj["points"] for _, obj in color]
        median, std = H.image_stats(gray, polygons)
        views = np.stack([H.make_input(gray, polygon, median, std) for polygon in polygons])
        poly_objects = poly[image]
        base_objects = base[image]
        base_ix = [i for i, obj in enumerate(base_objects)
                   if obj.get("label") in ("solar_panel", "hotspot")]
        raw_to_poly = assign([obj["points"] for _, obj in color],
                             [obj["points_v2"] for obj in poly_objects])
        base_to_poly = assign([base_objects[i]["points"] for i in base_ix],
                              [obj["points_v2"] for obj in poly_objects])
        poly_to_base = {pidx: base_ix[bidx] for bidx, pidx in base_to_poly.items()}
        for pos, (raw_index, _) in enumerate(color):
            pidx = raw_to_poly.get(pos)
            if pidx is None or pidx not in poly_to_base:
                continue
            key = (image, int(poly_to_base[pidx]))
            if key not in key_index:
                continue
            if key in crop_by_key:
                raise RuntimeError(f"duplicate test crop mapping for {key}")
            crop_by_key[key] = views[pos, 2]
            raw_color_rows += 1
    if set(crop_by_key) != set(keys):
        missing = len(set(keys) - set(crop_by_key))
        extra = len(set(crop_by_key) - set(keys))
        raise RuntimeError(f"test crop-to-score mapping mismatch: missing={missing}, extra={extra}")

    crop_matrix = np.stack([crop_by_key[key] for key in keys]).astype(np.float32)
    test_features = fingerprints(crop_matrix)
    test_images = np.asarray([key[0] for key in keys])
    similarity, neighbor = cuda_top1(test_features, test_features, test_images, test_images)
    matched = similarity >= THRESHOLD
    max_pair_rank = pair_rank.copy()
    max_pair_rank[matched] = np.maximum(pair_rank[matched], pair_rank[neighbor[matched]])
    combined = (1 - WEIGHT) * incumbent + WEIGHT * max_pair_rank

    candidate, full_swap_count = build_selection(base, keys, guard, combined)
    reconstructed_best, old_swap_count = build_selection(base, keys, guard, base_scores)
    if reconstructed_best != best:
        raise RuntimeError("baseline reconstruction does not exactly reproduce the confirmed best JSON")
    color_images = {image for image, _ in keys}
    expected_hotspots = sum(obj.get("label") == "hotspot" for rows in base.values() for obj in rows)
    candidate_hotspots = sum(obj.get("label") == "hotspot" for rows in candidate.values() for obj in rows)
    changed = [(image, i) for image in color_images for i, obj in enumerate(base[image])
               if obj.get("label") != candidate[image][i].get("label")]
    if candidate_hotspots != expected_hotspots or len(changed) != 2 * KEEP_SWAPS:
        raise RuntimeError("candidate failed quota or swap-count validation")
    for image, objects in base.items():
        if len(candidate[image]) != len(objects):
            raise RuntimeError(f"object count changed for {image}")
        for i, obj in enumerate(objects):
            if candidate[image][i].get("points") != obj.get("points"):
                raise RuntimeError(f"polygon geometry changed: {image}/{i}")
            if image not in color_images and candidate[image][i] != obj:
                raise RuntimeError(f"non-color output changed: {image}/{i}")

    OUT.write_text(json.dumps(candidate, ensure_ascii=False, allow_nan=False,
                              separators=(",", ":")), encoding="utf-8")
    neighbor_rank = pair_rank[neighbor]
    out_rows = []
    for i, row in enumerate(pred_rows):
        out_rows.append({**row,
                         "raw_crop_neighbor_image": str(test_images[neighbor[i]]),
                         "raw_crop_neighbor_cosine": float(similarity[i]),
                         "raw_crop_neighbor_pairwise_rank": float(neighbor_rank[i]),
                         "raw_crop_maxpool_applied": bool(matched[i]),
                         "maxpooled_pairwise_rank": float(max_pair_rank[i]),
                         "maxpooled_combined_rank": float(combined[i]),
                         "raw_crop_match_threshold": THRESHOLD})
    PRED_OUT.write_text(json.dumps(out_rows, ensure_ascii=False, allow_nan=False,
                                   separators=(",", ":")), encoding="utf-8")

    old_keys = set()
    for image in color_images:
        for i, (old_obj, new_obj) in enumerate(zip(best[image], candidate[image])):
            if old_obj.get("label") != new_obj.get("label"):
                old_keys.add((image, i))
    summary = {
        "candidate": str(OUT),
        "prediction_scores": str(PRED_OUT),
        "base": str(BASE),
        "confirmed_best": str(BEST),
        "method": "for test panels with a different-frame raw-crop neighbor cosine >= 0.95, max-pool the two pairwise ranks; keep the alpha-0.257 incumbent blend and apply 17 partial swaps",
        "test_color_score_rows": len(keys),
        "raw_color_panels_before_polygon_matching": raw_color_rows,
        "threshold_match_rows": int(matched.sum()),
        "threshold_match_fraction": float(matched.mean()),
        "similarity": {
            "mean": float(similarity.mean()),
            "median": float(np.median(similarity)),
            "p90": float(np.quantile(similarity, 0.90)),
            "p99": float(np.quantile(similarity, 0.99)),
        },
        "full_swap_opportunities": int(full_swap_count),
        "baseline_full_swap_opportunities": int(old_swap_count),
        "applied_partial_swaps": KEEP_SWAPS,
        "changed_labels_vs_base": len(changed),
        "labels_changed_vs_confirmed_best": len(old_keys),
        "hotspot_count_preserved": candidate_hotspots == expected_hotspots,
        "expected_color_hotspots": EXPECTED_COLOR_HOTSPOTS,
        "geometry_and_non_color_outputs_preserved": True,
        "oof_reference": json.loads((RESULTS / "pv_raw_panel_retrieval_oof_and_test.json")
                                     .read_text(encoding="utf-8")),
        "caveat": "This is an unscored candidate. The group-OOF max-pool proxy adds one quota hit (406 vs 405), concentrated in G04; do not replace the confirmed best until leaderboard validation.",
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
