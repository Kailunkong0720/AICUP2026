"""Build a pure palette-DG AIDEA submission from saved model scores."""
import json
from pathlib import Path

SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
OUT = Path(__import__("codex_paths").CODEX)
RESULTS = OUT / "results"
BASE = SOURCE / "submission_TC_consq_eoFixA.json"
RAW = WORK / "preds_test_tta.json"
REASONS = WORK / "reasons_TC.json"
SCORES = RESULTS / "preds_test_pv_palette_dg.json"
OUTPUT = RESULTS / "submission_pv_palette_dg_pure.json"
SUMMARY = RESULTS / "pv_palette_dg_pure_submission_build.json"


def main():
    original = json.loads(BASE.read_text(encoding="utf-8"))
    sub = json.loads(BASE.read_text(encoding="utf-8"))
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    reasons = json.loads(REASONS.read_text(encoding="utf-8"))
    rows = json.loads(SCORES.read_text(encoding="utf-8"))
    color_keys = {key for key, objects in raw.items()
                  if "/IR/" in key and any(o.get("color", False) for o in objects)}
    scores = {(r["image"], int(r["base_object_index"])): float(r["palette_dg_probability"])
              for r in rows}
    if not scores:
        raise RuntimeError("No model scores found")
    old_hotspots = [(key, i) for key in color_keys for i, obj in enumerate(sub[key])
                    if obj.get("label") == "hotspot"]
    target = len(old_hotspots)
    fixed = {(key, i) for key in color_keys for i, obj in enumerate(sub[key])
             if obj.get("label") == "hotspot" and (key, i) not in scores}
    remaining = target - len(fixed)
    if remaining < 0 or remaining > len(scores):
        raise RuntimeError(f"Cannot satisfy quota: target={target}, fixed={len(fixed)}, scored={len(scores)}")
    selected = fixed | set(sorted(scores, key=lambda k: scores[k], reverse=True)[:remaining])
    changes = 0
    for key in color_keys:
        eo_key = key.replace("/IR/", "/EO/")
        reason = reasons["hotspot_eo_crack" if any(o.get("label") == "crack"
                                                   for o in sub.get(eo_key, []))
                         else "hotspot_eo_ok"]
        for i, obj in enumerate(sub[key]):
            pair = (key, i)
            if pair not in scores:
                continue
            label = "hotspot" if pair in selected else "solar_panel"
            changes += int(obj.get("label") != label)
            obj["label"] = label
            if label == "hotspot":
                obj["reason"] = reason
            else:
                obj.pop("reason", None)

    if list(sub) != list(original):
        raise RuntimeError("Image keys changed")
    for key, old_objects in original.items():
        if len(sub[key]) != len(old_objects):
            raise RuntimeError(f"Object count changed: {key}")
        for i, old in enumerate(old_objects):
            new = sub[key][i]
            if new.get("points") != old.get("points"):
                raise RuntimeError(f"Geometry changed: {key} object {i}")
            if key not in color_keys and new != old:
                raise RuntimeError(f"Non-color object changed: {key} object {i}")
    final_count = sum(1 for key in color_keys for obj in sub[key]
                      if obj.get("label") == "hotspot")
    if final_count != target:
        raise RuntimeError(f"Hotspot quota mismatch: expected={target}, got={final_count}")
    OUTPUT.write_text(json.dumps(sub, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                      encoding="utf-8")
    result = {"candidate": str(OUTPUT), "base_submission": str(BASE),
              "selection": "pure three-seed palette-DG model probability; no Claude mix score",
              "color_images": len(color_keys), "color_panels_scored": len(scores),
              "fixed_unmatched_original_hotspots": len(fixed),
              "base_color_hotspots": target, "candidate_color_hotspots": final_count,
              "color_label_changes": changes,
              "non_color_predictions_and_all_geometry_preserved": True,
              "source_tree_read_only": str(SOURCE),
              "validation_limitation": "No ground-truth annotations exist for real color test images; score must be measured by the competition leaderboard."}
    SUMMARY.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
