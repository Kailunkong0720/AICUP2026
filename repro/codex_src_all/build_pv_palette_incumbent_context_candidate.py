"""Rerank only the incumbent protected pool using old palette-DG + context scores."""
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
OLD_PRED = RESULTS / "preds_test_pv_palette_incumbent_oldmodel.json"
CTX_PRED = RESULTS / "preds_test_pv_palette_context_a010.json"


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def main(beta=0.2):
    if not 0 <= beta <= 1:
        raise ValueError("beta must be between 0 and 1")
    old_rows = json.loads(OLD_PRED.read_text(encoding="utf-8"))
    ctx_rows = json.loads(CTX_PRED.read_text(encoding="utf-8"))
    old_keys = [(r["image"], int(r["base_object_index"])) for r in old_rows]
    ctx_keys = [(r["image"], int(r["base_object_index"])) for r in ctx_rows]
    if old_keys != ctx_keys or len(set(old_keys)) != len(old_keys):
        raise RuntimeError("old and context test scores do not align one-to-one")
    claude = np.asarray([r["claude_mix_score"] for r in old_rows], dtype=np.float64)
    if not np.array_equal(claude, np.asarray([r["claude_mix_score"] for r in ctx_rows], dtype=np.float64)):
        raise RuntimeError("old and context score files have different incumbent baselines")
    old_palette = np.asarray([r["palette_dg_probability"] for r in old_rows], dtype=np.float64)
    context = np.asarray([r["palette_dg_probability"] for r in ctx_rows], dtype=np.float64)
    claude_rank = rank01(claude)
    incumbent_rank = rank01(0.75 * claude_rank + 0.25 * rank01(old_palette))
    context_rank = rank01(context)
    rerank_score = (1 - beta) * incumbent_rank + beta * context_rank
    score = dict(zip(old_keys, rerank_score.tolist()))

    original = json.loads(BASE.read_text(encoding="utf-8"))
    sub = copy.deepcopy(original)
    color_keys = {k for k, _ in old_keys}
    candidate_set = set(old_keys)
    old_hot = {(k, i) for k in color_keys for i, o in enumerate(sub[k]) if o.get("label") == "hotspot"}
    target = len(old_hot)
    fixed = {(k, i) for k, i in old_hot if (k, i) not in candidate_set}
    remaining = target - len(fixed)
    if target != 900 or len(old_keys) != 16336 or len(color_keys) != 200:
        raise RuntimeError(f"unexpected dimensions: hotspots={target}, panels={len(old_keys)}, images={len(color_keys)}")

    base_order = np.argsort(-claude, kind="stable")
    protect = min(790, remaining, len(old_keys))
    pool = min(1400, len(old_keys))
    available = base_order[protect:pool]
    extra = remaining - protect
    if extra < 0 or extra > len(available):
        raise RuntimeError("cannot fill protected quota from candidate pool")
    selected = set(fixed) | {old_keys[i] for i in base_order[:protect]}
    selected.update(old_keys[i] for i in available[np.argsort(-rerank_score[available], kind="stable")[:extra]])
    if len(selected) != target:
        raise RuntimeError(f"selected {len(selected)} hotspots; expected {target}")

    reasons = json.loads((WORK / "reasons_TC.json").read_text(encoding="utf-8"))
    changes = 0
    for key in color_keys:
        eo_key = key.replace("/IR/", "/EO/")
        has_crack = any(o.get("label") == "crack" for o in sub.get(eo_key, []))
        reason = reasons["hotspot_eo_crack" if has_crack else "hotspot_eo_ok"]
        for i, obj in enumerate(sub[key]):
            pair = (key, i)
            if pair not in score:
                continue
            label = "hotspot" if pair in selected else "solar_panel"
            if obj.get("label") != label:
                changes += 1
            obj["label"] = label
            if label == "hotspot":
                obj["reason"] = reason
            else:
                obj.pop("reason", None)

    got = sum(1 for k in color_keys for o in sub[k] if o.get("label") == "hotspot")
    if got != target or list(sub) != list(original):
        raise RuntimeError("submission quota or image keys changed")
    for key, objects in original.items():
        if len(sub[key]) != len(objects):
            raise RuntimeError(f"object count changed for {key}")
        for i, old in enumerate(objects):
            new = sub[key][i]
            if old.get("points") != new.get("points"):
                raise RuntimeError(f"polygon changed for {key}/{i}")
            if key not in color_keys and old != new:
                raise RuntimeError(f"non-color object changed for {key}/{i}")

    stem = f"b{int(round(beta * 100)):03d}"
    candidate = RESULTS / f"submission_pv_palette_context_residual_{stem}_protected790_pool1400.json"
    pred_out = RESULTS / f"preds_test_pv_palette_context_residual_{stem}.json"
    summary_out = RESULTS / f"pv_palette_context_residual_{stem}_submission_build.json"
    candidate.write_text(json.dumps(sub, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    pred_out.write_text(json.dumps([{"image": k, "base_object_index": i,
        "incumbent_rank": float(incumbent_rank[j]), "context_rank": float(context_rank[j]),
        "combined_rank": float(rerank_score[j])} for j, (k, i) in enumerate(old_keys)], ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    summary = {"candidate": str(candidate), "base_submission": str(BASE),
        "incumbent_policy": {"claude_mix_rank": 0.75, "old_palette_dg_rank": 0.25},
        "context_additional_weight": beta, "protected_claude_rank_core": protect,
        "reorder_pool": pool, "color_images": len(color_keys), "matched_panels": len(old_keys),
        "hotspots": got, "json_label_changes_vs_incumbent": changes,
        "geometry_and_non_color_predictions_preserved": True,
        "validation": "OOF incumbent-plus-context proxy; actual leaderboard is unknown until submitted"}
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.2)
