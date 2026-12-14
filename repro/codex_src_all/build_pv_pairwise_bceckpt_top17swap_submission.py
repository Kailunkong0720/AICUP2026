"""Build a conservative partial-swap candidate from the scored 5% BCE checkpoint submission."""
import copy
import json
from pathlib import Path

ROOT = Path(__import__("codex_paths").CODEX)
RESULTS = ROOT / "results"
BASE = RESULTS / "submission_pv_palette_dg_protected790_pool1400.json"
FULL = RESULTS / "submission_pv_palette_pairwise_bceckpt_c005_protected790_pool1400.json"
PREDS = RESULTS / "preds_test_pv_pairwise_bceckpt_c005.json"
OUT = RESULTS / "submission_pv_palette_pairwise_bceckpt_top17swaps_protected790.json"
SUMMARY = RESULTS / "pv_palette_pairwise_bceckpt_top17swaps_build.json"
KEEP_SWAPS = 17


def main():
    base = json.loads(BASE.read_text(encoding="utf-8"))
    full = json.loads(FULL.read_text(encoding="utf-8"))
    pred_rows = json.loads(PREDS.read_text(encoding="utf-8"))
    score = {(r["image"], int(r["base_object_index"])): float(r["combined_rank"])
             for r in pred_rows}
    if len(score) != len(pred_rows):
        raise RuntimeError("duplicate model-scored panel key")

    color_images = {r["image"] for r in pred_rows}
    additions, removals = [], []
    for image in color_images:
        if image not in base or image not in full:
            raise RuntimeError(f"missing color image {image}")
        for i, old in enumerate(base[image]):
            old_hot = old.get("label") == "hotspot"
            new_hot = full[image][i].get("label") == "hotspot"
            if old_hot == new_hot:
                continue
            key = (image, i)
            if key not in score:
                raise RuntimeError(f"changed panel has no rank score: {key}")
            (additions if new_hot else removals).append((score[key], key))

    if len(additions) != len(removals):
        raise RuntimeError("full candidate does not preserve the hotspot quota")
    if len(additions) < KEEP_SWAPS:
        raise RuntimeError(f"only {len(additions)} candidate swaps; need {KEEP_SWAPS}")

    # Keep the strongest model-supported additions and remove the weakest-ranked
    # incumbent hotspots. This applies only the top 17 of the full candidate's swaps.
    chosen_add = [key for _, key in sorted(additions, reverse=True)[:KEEP_SWAPS]]
    chosen_remove = [key for _, key in sorted(removals)[:KEEP_SWAPS]]
    out = copy.deepcopy(base)
    for image, i in chosen_add:
        target = full[image][i]
        out[image][i]["label"] = "hotspot"
        if "reason" in target:
            out[image][i]["reason"] = target["reason"]
    for image, i in chosen_remove:
        out[image][i]["label"] = "solar_panel"
        out[image][i].pop("reason", None)

    changes = sum(out[k][i].get("label") != base[k][i].get("label")
                  for k in out for i in range(len(out[k])))
    if changes != 2 * KEEP_SWAPS:
        raise RuntimeError(f"expected {2 * KEEP_SWAPS} changed labels, got {changes}")
    total_base = sum(obj.get("label") == "hotspot" for rows in base.values() for obj in rows)
    total_out = sum(obj.get("label") == "hotspot" for rows in out.values() for obj in rows)
    if total_base != total_out:
        raise RuntimeError(f"hotspot quota changed: {total_base} != {total_out}")
    if list(out) != list(base):
        raise RuntimeError("image key order changed")
    for key in base:
        if len(out[key]) != len(base[key]):
            raise RuntimeError(f"object count changed: {key}")
        for i, old in enumerate(base[key]):
            if out[key][i].get("points") != old.get("points"):
                raise RuntimeError(f"polygon geometry changed: {key}/{i}")
            if key not in color_images and out[key][i] != old:
                raise RuntimeError(f"non-color output changed: {key}/{i}")

    OUT.write_text(json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                   encoding="utf-8")
    summary = {
        "candidate": str(OUT),
        "base_submission": str(BASE),
        "source_candidate": str(FULL),
        "source_candidate_AIDEA_score": 0.8711398,
        "verified_best_AIDEA_score": 0.8731723,
        "kept_model_supported_swaps": KEEP_SWAPS,
        "changed_color_labels": changes,
        "base_hotspot_count": total_base,
        "candidate_hotspot_count": total_out,
        "color_images": len(color_images),
        "geometry_and_non_color_predictions_preserved": True,
        "candidate_AIDEA_score": None,
        "caveat": "partial swaps are an experimental follow-up; only AIDEA scoring can establish improvement",
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
