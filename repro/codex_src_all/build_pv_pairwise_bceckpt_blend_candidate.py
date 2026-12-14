"""Build a leaderboard candidate from saved pairwise model ranks at a tuned blend weight."""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__import__("codex_paths").CODEX)
RESULTS = ROOT / "results"
BASE = RESULTS / "submission_pv_palette_dg_protected790_pool1400.json"
SOURCE_FULL = RESULTS / "submission_pv_palette_pairwise_bceckpt_c005_protected790_pool1400.json"
SOURCE_PREDS = RESULTS / "preds_test_pv_pairwise_bceckpt_c005.json"

WEIGHT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.20
KEEP_SWAPS = int(sys.argv[2]) if len(sys.argv) > 2 else 17
PROTECT = 790
POOL = int(sys.argv[3]) if len(sys.argv) > 3 else 1400
if not 0 < WEIGHT < 1:
    raise ValueError("blend weight must be between 0 and 1")
if KEEP_SWAPS < 1:
    raise ValueError("swap count must be positive")

PERCENT = WEIGHT * 100
PERCENT_TAG = (f"{PERCENT:05.1f}".replace(".", "")
               if not PERCENT.is_integer() else f"{round(PERCENT):03d}")
TAG = f"a{PERCENT_TAG}_top{KEEP_SWAPS}swaps_protected{PROTECT}_pool{POOL}"
OUT = RESULTS / f"submission_pv_pairwise_bceckpt_{TAG}.json"
PRED_OUT = RESULTS / f"preds_test_pv_pairwise_bceckpt_{TAG}.json"
SUMMARY = RESULTS / f"pv_pairwise_bceckpt_{TAG}_build.json"


def rank01(values):
    ordered = sorted(range(len(values)), key=lambda i: (values[i], i))
    ranks = [0.0] * len(values)
    denom = max(len(values) - 1, 1)
    for rank, index in enumerate(ordered):
        ranks[index] = rank / denom
    return ranks


def main():
    base = json.loads(BASE.read_text(encoding="utf-8"))
    full_source = json.loads(SOURCE_FULL.read_text(encoding="utf-8"))
    pred_rows = json.loads(SOURCE_PREDS.read_text(encoding="utf-8"))
    keys = [(row["image"], int(row["base_object_index"])) for row in pred_rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate panel score keys")
    if len(keys) != 16336:
        raise RuntimeError(f"expected 16336 scored color panels, got {len(keys)}")

    claude = [float(row["claude_mix_score"]) for row in pred_rows]
    incumbent = [float(row["incumbent_rank"]) for row in pred_rows]
    pairwise = [float(row["pairwise_loss_rank"]) for row in pred_rows]
    claude_rank = rank01(claude)
    combined = [(1.0 - WEIGHT) * inc + WEIGHT * pair
                for inc, pair in zip(incumbent, pairwise)]
    color_keys = {key for key, _ in keys}
    row_index = {key: i for i, key in enumerate(keys)}

    old_hotspots = {(image, i) for image in color_keys
                    for i, obj in enumerate(base[image])
                    if obj.get("label") == "hotspot"}
    target = len(old_hotspots)
    fixed_unmatched = old_hotspots - set(keys)
    remaining = target - len(fixed_unmatched)
    protect = min(PROTECT, remaining, len(keys))
    order = sorted(range(len(keys)), key=lambda i: (-claude_rank[i], i))
    protected = {keys[i] for i in order[:protect]}
    pool_order = order[:min(POOL, len(order))]
    available = pool_order[protect:]
    extra = remaining - len(protected)
    if extra < 0 or extra > len(available):
        raise RuntimeError(f"cannot fill quota: remaining={remaining}, available={len(available)}")
    selected = set(fixed_unmatched) | protected
    if extra:
        selected.update(keys[i] for i in sorted(available,
                                                key=lambda i: (-combined[i], i))[:extra])

    additions, removals = [], []
    for key in keys:
        was_hot = base[key[0]][key[1]].get("label") == "hotspot"
        is_hot = key in selected
        if was_hot != is_hot:
            (additions if is_hot else removals).append(key)
    if len(additions) != len(removals) or len(additions) < KEEP_SWAPS:
        raise RuntimeError(f"invalid swap counts: additions={len(additions)}, removals={len(removals)}")

    chosen_add = sorted(additions, key=lambda key: (-combined[row_index[key]], key))[:KEEP_SWAPS]
    chosen_remove = sorted(removals, key=lambda key: (combined[row_index[key]], key))[:KEEP_SWAPS]
    out = copy.deepcopy(base)
    for image, index in chosen_add:
        out[image][index]["label"] = "hotspot"
        source_obj = full_source[image][index]
        if "reason" in source_obj:
            out[image][index]["reason"] = source_obj["reason"]
    for image, index in chosen_remove:
        out[image][index]["label"] = "solar_panel"
        out[image][index].pop("reason", None)

    changed = sum(out[key][i].get("label") != base[key][i].get("label")
                  for key in out for i in range(len(out[key])))
    if changed != KEEP_SWAPS * 2:
        raise RuntimeError(f"expected {KEEP_SWAPS * 2} label changes, got {changed}")
    candidate_hotspots = sum(obj.get("label") == "hotspot"
                             for objects in out.values() for obj in objects)
    base_hotspots = sum(obj.get("label") == "hotspot"
                        for objects in base.values() for obj in objects)
    if candidate_hotspots != base_hotspots:
        raise RuntimeError(f"hotspot count changed: {base_hotspots} -> {candidate_hotspots}")
    if list(out) != list(base):
        raise RuntimeError("image-key order changed")
    for image, objects in base.items():
        if len(out[image]) != len(objects):
            raise RuntimeError(f"object count changed in {image}")
        for i, obj in enumerate(objects):
            if out[image][i].get("points") != obj.get("points"):
                raise RuntimeError(f"polygon geometry changed: {image}/{i}")
            if image not in color_keys and out[image][i] != obj:
                raise RuntimeError(f"non-color prediction changed: {image}/{i}")

    OUT.write_text(json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                   encoding="utf-8")
    blended_rows = []
    for i, row in enumerate(pred_rows):
        blended_rows.append({**row, "combined_rank": combined[i], "blend_weight": WEIGHT})
    PRED_OUT.write_text(json.dumps(blended_rows, ensure_ascii=False, allow_nan=False,
                                   separators=(",", ":")), encoding="utf-8")
    oof_sweep = json.loads((RESULTS / "pv_pairwise_bceckpt_partial_swap_sweep_oof.json")
                           .read_text(encoding="utf-8"))
    oof_alpha_names = {
        0.15: "alpha015",
        0.20: "alpha020",
        0.225: "alpha0225",
        0.25: "alpha025",
        0.30: "alpha030",
    }
    oof_k_key = str(KEEP_SWAPS)
    oof_metrics = {}
    for model_key, output_name in (
        ("ensemble_47_48_49", "ensemble_47_48_49"),
        ("ensemble_47_48_49_51", "ensemble_47_48_49_51"),
    ):
        for alpha, alpha_name in oof_alpha_names.items():
            checkpoint = oof_sweep["results"][model_key][str(alpha)]["curve"].get(oof_k_key)
            if checkpoint is None:
                continue
            oof_metrics[f"{output_name}_{alpha_name}"] = checkpoint["tp"]

    summary = {
        "candidate": str(OUT),
        "base_submission": str(BASE),
        "source_model_prediction_file": str(SOURCE_PREDS),
        "model": "timm:convnext_tiny.fb_in22k_ft_in1k",
        "blend": {"incumbent_rank": 1.0 - WEIGHT, "pairwise_loss_rank": WEIGHT},
        "protected_claude_rank_core": protect,
        "reorder_pool": min(POOL, len(keys)),
        "full_model_supported_swaps": len(additions),
        "kept_model_supported_swaps": KEEP_SWAPS,
        "changed_color_labels": changed,
        "base_hotspot_count": base_hotspots,
        "candidate_hotspot_count": candidate_hotspots,
        "color_images": len(color_keys),
        "geometry_and_non_color_predictions_preserved": True,
        "oof_reference": {
            "pool1400_incumbent_quota_tp": 403,
            f"pool1400_partial_swap_k{KEEP_SWAPS}": oof_metrics,
            "caveat": "OOF gain is a screening result over three source groups, not a guaranteed leaderboard gain",
        },
        "candidate_AIDEA_score": None,
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
