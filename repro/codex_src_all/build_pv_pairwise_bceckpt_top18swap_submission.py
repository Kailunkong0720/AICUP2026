"""Build an incremental top-k swap candidate (default k=18)."""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__import__("codex_paths").CODEX)
RESULTS = ROOT / "results"
BASE = RESULTS / "submission_pv_palette_dg_protected790_pool1400.json"
FULL = RESULTS / "submission_pv_palette_pairwise_bceckpt_c005_protected790_pool1400.json"
PREDS = RESULTS / "preds_test_pv_pairwise_bceckpt_c005.json"
KEEP_SWAPS = int(sys.argv[1]) if len(sys.argv) > 1 else 18
if KEEP_SWAPS < 1:
    raise ValueError("swap count must be positive")
OUT = RESULTS / f"submission_pv_palette_pairwise_bceckpt_top{KEEP_SWAPS}swaps_protected790.json"
SUMMARY = RESULTS / f"pv_palette_pairwise_bceckpt_top{KEEP_SWAPS}swaps_build.json"


def main():
    base = json.loads(BASE.read_text(encoding="utf-8"))
    full = json.loads(FULL.read_text(encoding="utf-8"))
    pred_rows = json.loads(PREDS.read_text(encoding="utf-8"))
    score = {(row["image"], int(row["base_object_index"])): float(row["combined_rank"])
             for row in pred_rows}
    if len(score) != len(pred_rows):
        raise RuntimeError("duplicate model-scored panel key")

    color_images = {row["image"] for row in pred_rows}
    additions, removals = [], []
    for image in color_images:
        if image not in base or image not in full:
            raise RuntimeError(f"missing color image {image}")
        for index, old in enumerate(base[image]):
            old_hot = old.get("label") == "hotspot"
            new_hot = full[image][index].get("label") == "hotspot"
            if old_hot == new_hot:
                continue
            key = (image, index)
            if key not in score:
                raise RuntimeError(f"changed panel has no model rank: {key}")
            (additions if new_hot else removals).append((score[key], key))

    if len(additions) != len(removals) or len(additions) < KEEP_SWAPS:
        raise RuntimeError(f"invalid source swap counts: add={len(additions)}, remove={len(removals)}")
    chosen_add = [key for _, key in sorted(additions, reverse=True)[:KEEP_SWAPS]]
    chosen_remove = [key for _, key in sorted(removals)[:KEEP_SWAPS]]
    out = copy.deepcopy(base)
    for image, index in chosen_add:
        target = full[image][index]
        out[image][index]["label"] = "hotspot"
        if "reason" in target:
            out[image][index]["reason"] = target["reason"]
    for image, index in chosen_remove:
        out[image][index]["label"] = "solar_panel"
        out[image][index].pop("reason", None)

    changed = sum(out[key][i].get("label") != base[key][i].get("label")
                  for key in out for i in range(len(out[key])))
    if changed != 2 * KEEP_SWAPS:
        raise RuntimeError(f"expected 36 label changes, got {changed}")
    base_hot = sum(obj.get("label") == "hotspot" for rows in base.values() for obj in rows)
    out_hot = sum(obj.get("label") == "hotspot" for rows in out.values() for obj in rows)
    if base_hot != out_hot:
        raise RuntimeError(f"hotspot count changed: {base_hot} -> {out_hot}")
    if list(out) != list(base):
        raise RuntimeError("image-key order changed")
    for image, objects in base.items():
        if len(out[image]) != len(objects):
            raise RuntimeError(f"object count changed in {image}")
        for i, old in enumerate(objects):
            if out[image][i].get("points") != old.get("points"):
                raise RuntimeError(f"polygon geometry changed: {image}/{i}")
            if image not in color_images and out[image][i] != old:
                raise RuntimeError(f"non-color prediction changed: {image}/{i}")

    OUT.write_text(json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                   encoding="utf-8")
    summary = {
        "candidate": str(OUT),
        "base_submission": str(BASE),
        "leaderboard_improved_comparator": f"submission_pv_palette_pairwise_bceckpt_top{KEEP_SWAPS - 1}swaps_protected790.json" if KEEP_SWAPS > 1 else str(BASE),
        "source_candidate": str(FULL),
        "previous_comparator_AIDEA_score": {17: 0.8740185, 18: 0.8740185}.get(KEEP_SWAPS - 1),
        "previous_verified_best_AIDEA_score": 0.8731723,
        "kept_model_supported_swaps": KEEP_SWAPS,
        "changed_color_labels": changed,
        "base_total_hotspots": base_hot,
        "candidate_total_hotspots": out_hot,
        "color_images": len(color_images),
        "geometry_and_non_color_predictions_preserved": True,
        "candidate_AIDEA_score": None,
        "caveat": f"top{KEEP_SWAPS} adds only the next model-supported swap to top{KEEP_SWAPS - 1}; AIDEA scoring is required to decide whether it helps",
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
