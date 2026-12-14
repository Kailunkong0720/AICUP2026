"""Build a conservative variable-hotspot-count probe from a scored candidate."""
import json
import sys
from pathlib import Path


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE_ROOT = Path(__import__("codex_paths").AICUP)
RESULTS = ROOT / "results"
SOURCE_CANDIDATE = RESULTS / "submission_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json"
SOURCE_ROWS = RESULTS / "preds_test_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json"
TARGET_COLOR_HOTSPOTS = int(sys.argv[1]) if len(sys.argv) > 1 else 850
PROTECTED_CORE = 790
CURRENT_COLOR_HOTSPOTS = 900
POOL = 1400
TAG = f"a0257_top17_hot{TARGET_COLOR_HOTSPOTS}_protected{PROTECTED_CORE}_pool{POOL}"
OUT = RESULTS / f"submission_pv_pairwise_bceckpt_{TAG}.json"
SUMMARY = RESULTS / f"pv_pairwise_bceckpt_{TAG}_build.json"


def rank01(values):
    ordered = sorted(range(len(values)), key=lambda i: (values[i], i))
    ranks = [0.0] * len(values)
    denom = max(len(values) - 1, 1)
    for rank, index in enumerate(ordered):
        ranks[index] = rank / denom
    return ranks


def main():
    if not 0 < TARGET_COLOR_HOTSPOTS <= POOL:
        raise ValueError("target quota must be between 1 and the 1,400-panel candidate pool")

    base = json.loads(SOURCE_CANDIDATE.read_text(encoding="utf-8"))
    rows = json.loads(SOURCE_ROWS.read_text(encoding="utf-8"))
    full_source = json.loads(
        (RESULTS / "submission_pv_palette_pairwise_bceckpt_c005_protected790_pool1400.json")
        .read_text(encoding="utf-8")
    )
    reasons = json.loads(
        (SOURCE_ROOT / "work" / "reasons_TC.json").read_text(encoding="utf-8")
    )
    keys = [(row["image"], int(row["base_object_index"])) for row in rows]
    if len(keys) != 16336 or len(set(keys)) != len(keys):
        raise RuntimeError("expected 16,336 unique scored color-panel rows")
    if any(image not in base or index >= len(base[image]) for image, index in keys):
        raise RuntimeError("scored panel indices do not align with the source submission")

    color_images = {image for image, _ in keys}
    color_hotspots = {
        (image, index)
        for image in color_images
        for index, obj in enumerate(base[image])
        if obj.get("label") == "hotspot"
    }
    if len(color_hotspots) != CURRENT_COLOR_HOTSPOTS:
        raise RuntimeError(f"expected {CURRENT_COLOR_HOTSPOTS} color hotspots, got {len(color_hotspots)}")

    row_keys = set(keys)
    fixed_unmatched = color_hotspots - row_keys
    removable_pool = color_hotspots & row_keys
    claude_rank = rank01([float(row["claude_mix_score"]) for row in rows])
    guard_order = sorted(range(len(rows)), key=lambda i: (-claude_rank[i], i))
    core = {keys[i] for i in guard_order[:PROTECTED_CORE]}
    if len(core) != PROTECTED_CORE or not core <= color_hotspots:
        raise RuntimeError("the protected core is not fully present in the source candidate")

    target_matched = TARGET_COLOR_HOTSPOTS - len(fixed_unmatched)
    current_matched = removable_pool | (core & row_keys)
    keep_outside_core = target_matched - len(core)
    current_outside_core = removable_pool - core
    row_by_key = {key: row for key, row in zip(keys, rows)}
    out = json.loads(json.dumps(base))
    to_remove_keys = []
    to_add_keys = []
    if TARGET_COLOR_HOTSPOTS < CURRENT_COLOR_HOTSPOTS:
        to_remove = len(current_outside_core) - keep_outside_core
        if keep_outside_core < 0 or to_remove <= 0 or to_remove > len(current_outside_core):
            raise RuntimeError("requested quota cannot be reached while preserving the protected core")
        to_remove_keys = sorted(
            current_outside_core,
            key=lambda key: (float(row_by_key[key]["combined_rank"]), key),
        )[:to_remove]
        for image, index in to_remove_keys:
            out[image][index]["label"] = "solar_panel"
            out[image][index].pop("reason", None)
    elif TARGET_COLOR_HOTSPOTS > CURRENT_COLOR_HOTSPOTS:
        to_add = target_matched - len(current_matched)
        if keep_outside_core < len(current_outside_core):
            raise RuntimeError("requested quota conflicts with the protected core")
        pool_keys = {keys[i] for i in guard_order[:POOL]}
        addable = (pool_keys - core - color_hotspots)
        if to_add <= 0 or to_add > len(addable):
            raise RuntimeError("requested quota cannot be reached from the ranked candidate pool")
        to_add_keys = sorted(
            addable,
            key=lambda key: (-float(row_by_key[key]["combined_rank"]), key),
        )[:to_add]
        for image, index in to_add_keys:
            obj = out[image][index]
            obj["label"] = "hotspot"
            source_obj = full_source[image][index]
            if "reason" in source_obj:
                obj["reason"] = source_obj["reason"]
            else:
                eo_key = image.replace("/IR/", "/EO/")
                has_crack = any(
                    item.get("label") == "crack" for item in base.get(eo_key, [])
                )
                obj["reason"] = reasons["hotspot_eo_crack" if has_crack else "hotspot_eo_ok"]
    else:
        raise ValueError("target quota must differ from the current 900-hotspot quota")

    previous_summary = {}
    if SUMMARY.exists():
        previous_summary = json.loads(SUMMARY.read_text(encoding="utf-8"))

    candidate_color_hotspots = sum(
        obj.get("label") == "hotspot"
        for image in color_images
        for obj in out[image]
    )
    if candidate_color_hotspots != TARGET_COLOR_HOTSPOTS:
        raise RuntimeError(
            f"candidate color quota is {candidate_color_hotspots}, expected {TARGET_COLOR_HOTSPOTS}"
        )
    if list(out) != list(base):
        raise RuntimeError("image-key order changed")

    polygon_count = 0
    for image, objects in base.items():
        if len(out[image]) != len(objects):
            raise RuntimeError(f"object count changed for {image}")
        polygon_count += len(objects)
        for index, obj in enumerate(objects):
            if out[image][index].get("points") != obj.get("points"):
                raise RuntimeError(f"polygon geometry changed at {image}/{index}")
            if image not in color_images and out[image][index] != obj:
                raise RuntimeError(f"non-color prediction changed at {image}/{index}")

    OUT.write_text(
        json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    summary = {
        "candidate": str(OUT),
        "source_candidate": str(SOURCE_CANDIDATE),
        "source_panel_scores": str(SOURCE_ROWS),
        "model_blend_weight": 0.257,
        "current_color_hotspots": CURRENT_COLOR_HOTSPOTS,
        "target_color_hotspots": TARGET_COLOR_HOTSPOTS,
        "protected_core": PROTECTED_CORE,
        "candidate_pool": POOL,
        "added_highest_rank_noncore_panels": len(to_add_keys),
        "removed_lowest_rank_noncore_hotspots": len(to_remove_keys),
        "total_hotspots_before": sum(
            obj.get("label") == "hotspot" for objects in base.values() for obj in objects
        ),
        "total_hotspots_after": sum(
            obj.get("label") == "hotspot" for objects in out.values() for obj in objects
        ),
        "image_keys": len(out),
        "polygons": polygon_count,
        "geometry_and_non_color_predictions_preserved": True,
        "oof_reference": {
            "quota_900": {
                "selected_panels": 1312,
                "true_positives": 405,
                "panel_f1_proxy": 0.4613,
                "panel_iou_proxy": 0.2998,
            },
            "quota_850": {
                "selected_panels": 1239,
                "true_positives": 402,
                "fold_true_positives": [190, 174, 38],
                "panel_f1_proxy": 0.4777,
                "panel_iou_proxy": 0.3138,
            },
            "quota_925": {
                "selected_panels": 1349,
                "true_positives": 407,
                "fold_true_positives": [190, 179, 38],
                "panel_f1_proxy": 0.4540,
                "panel_iou_proxy": 0.2937,
            },
            "quota_910": {
                "selected_panels": 1327,
                "true_positives": 406,
                "fold_true_positives": [190, 178, 38],
                "panel_f1_proxy": 0.4585,
                "panel_iou_proxy": 0.2974,
            },
            "caveat": "group-OOF quota proxies do not establish leaderboard improvement under test-domain shift",
        },
        "user_reported_AIDEA_result": previous_summary.get("user_reported_AIDEA_result"),
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
