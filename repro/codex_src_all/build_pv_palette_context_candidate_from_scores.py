"""Rebuild a context-rank candidate from saved test scores without rerunning inference."""
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
BASE = RESULTS / "submission_pv_palette_dg_protected790_pool1400.json"
PRED = RESULTS / "preds_test_pv_palette_context_a010.json"


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def main(alpha: float) -> None:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    rows = json.loads(PRED.read_text(encoding="utf-8"))
    original = json.loads(BASE.read_text(encoding="utf-8"))
    sub = copy.deepcopy(original)
    candidates = [(r["image"], int(r["base_object_index"])) for r in rows]
    if candidates != sorted(candidates):
        raise RuntimeError("saved score rows are not in deterministic candidate order")
    mix = {k: float(r["claude_mix_score"]) for k, r in zip(candidates, rows)}
    model = {k: float(r["palette_dg_probability"]) for k, r in zip(candidates, rows)}
    color_keys = {k for k, _ in candidates}
    base_rank = rank01([mix[k] for k in candidates])
    model_rank = rank01([model[k] for k in candidates])
    combined = (1.0 - alpha) * base_rank + alpha * model_rank
    candidate_score = dict(zip(candidates, combined.tolist()))

    old_hotspots = [(key, i) for key in color_keys for i, obj in enumerate(sub[key]) if obj.get("label") == "hotspot"]
    target = len(old_hotspots)
    fixed = {(key, i) for key in color_keys for i, obj in enumerate(sub[key])
             if obj.get("label") == "hotspot" and (key, i) not in candidate_score}
    remaining = target - len(fixed)
    if target != 900 or len(candidates) != 16336 or len(color_keys) != 200:
        raise RuntimeError(f"unexpected color data dimensions: hotspots={target}, candidates={len(candidates)}, images={len(color_keys)}")

    selected = set(fixed)
    base_order = sorted(candidates, key=lambda k: mix[k], reverse=True)
    protect = min(790, remaining, len(base_order))
    pool = min(1400, len(base_order))
    available = base_order[protect:pool]
    extra = remaining - protect
    if extra < 0 or extra > len(available):
        raise RuntimeError("protected core and pool cannot fill the hotspot quota")
    selected.update(base_order[:protect])
    selected.update(sorted(available, key=lambda k: candidate_score[k], reverse=True)[:extra])

    reasons = json.loads((WORK / "reasons_TC.json").read_text(encoding="utf-8"))
    changes = 0
    for key in color_keys:
        eo_key = key.replace("/IR/", "/EO/")
        has_crack = any(o.get("label") == "crack" for o in sub.get(eo_key, []))
        reason = reasons["hotspot_eo_crack" if has_crack else "hotspot_eo_ok"]
        for i, obj in enumerate(sub[key]):
            pair = (key, i)
            if pair not in candidate_score:
                continue
            label = "hotspot" if pair in selected else "solar_panel"
            if obj.get("label") != label:
                changes += 1
            obj["label"] = label
            if label == "hotspot":
                obj["reason"] = reason
            else:
                obj.pop("reason", None)

    output_hotspots = sum(1 for key in color_keys for obj in sub[key] if obj.get("label") == "hotspot")
    if output_hotspots != target:
        raise RuntimeError(f"quota mismatch: expected {target}, got {output_hotspots}")
    if list(sub) != list(original):
        raise RuntimeError("submission image key order changed")
    for key, old_objects in original.items():
        if len(sub[key]) != len(old_objects):
            raise RuntimeError(f"object count changed for {key}")
        for i, old in enumerate(old_objects):
            new = sub[key][i]
            if new.get("points") != old.get("points"):
                raise RuntimeError(f"polygon geometry changed for {key} object {i}")
            if key not in color_keys and new != old:
                raise RuntimeError(f"non-color object changed for {key} object {i}")

    stem = f"a{int(round(alpha * 100)):03d}"
    candidate = RESULTS / f"submission_pv_palette_context_dg_{stem}_protected790_pool1400.json"
    pred_out = RESULTS / f"preds_test_pv_palette_context_{stem}.json"
    summary_out = RESULTS / f"pv_palette_context_{stem}_submission_build.json"
    candidate.write_text(json.dumps(sub, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    pred_rows = [{"image": k, "base_object_index": i, "combined_rank_score": candidate_score[(k, i)],
                  "claude_mix_score": mix[(k, i)], "palette_dg_probability": model[(k, i)]} for k, i in candidates]
    pred_out.write_text(json.dumps(pred_rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    summary = {
        "candidate": str(candidate), "base_submission": str(BASE), "blend": {"Claude_mix_rank": 1 - alpha, "context_dg_rank": alpha},
        "protected_claude_rank_core": protect, "reorder_pool_by_blend": pool, "color_images": len(color_keys),
        "color_panels_matched_and_scored": len(candidates), "base_color_hotspots": target,
        "candidate_color_hotspots": output_hotspots, "color_label_changes": changes,
        "non_color_predictions_and_all_geometry_preserved": True, "source_tree_read_only": str(SOURCE),
        "validation_reference": "OOF synthetic-palette quota proxy; actual leaderboard score unknown until submission",
    }
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.2)
