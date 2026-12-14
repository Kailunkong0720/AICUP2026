"""Build a conservative P1-informed candidate from the user's best submission.

Only 13 color-IR hotspot labels are swapped. P1 ranking is used for test panels
whose nearest AIDEA training neighbor belongs to G04, the only held-out group
where the external detector improved the fixed-quota OOF score. Other groups
receive a neutral P1 rank. All inputs remain read-only and outputs stay in D:.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
RESULTS = ROOT / "results"
BASE = RESULTS / "baseline_current_0.8798597.json"
ROWS = RESULTS / "preds_test_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json"
P1 = RESULTS / "pvhsd_p1_test_scores.npz"
NEIGHBORS = RESULTS / "pv_raw_panel_retrieval_oof_scores.npz"
REASONS = SOURCE / "work" / "reasons_TC.json"
OUT = RESULTS / "FINAL_submission_fg_col0.5t_gadq_pvhsd_p1_g04_13swap.json"
SUMMARY = RESULTS / "pvhsd_p1_g04_candidate_build.json"
PROTECT = 790
POOL = 1400
SWAPS = 13
P1_WEIGHT = 0.05


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    base = json.loads(BASE.read_text(encoding="utf-8"))
    rows = json.loads(ROWS.read_text(encoding="utf-8"))
    reasons = json.loads(REASONS.read_text(encoding="utf-8"))
    if len(rows) != 16336:
        raise RuntimeError(f"expected 16,336 scored color panels, got {len(rows)}")

    keys = [(str(row["image"]), int(row["base_object_index"])) for row in rows]
    if len(set(keys)) != len(keys):
        raise RuntimeError("duplicate scored panel keys")
    if not np.isfinite([float(row["claude_mix_score"]) for row in rows]).all():
        raise RuntimeError("invalid guard scores")
    if not np.isfinite([float(row["combined_rank"]) for row in rows]).all():
        raise RuntimeError("invalid incumbent scores")
    color_images = {image for image, _ in keys}
    if len(color_images) != 200:
        raise RuntimeError(f"expected 200 color IR images, got {len(color_images)}")
    for image, index in keys:
        if image not in base or index < 0 or index >= len(base[image]):
            raise RuntimeError(f"scored panel does not align with baseline: {image}/{index}")

    p1 = np.load(P1, allow_pickle=False)
    p1_score = {
        (str(image), int(index)): float(score)
        for image, index, score in zip(p1["image"], p1["object_index"], p1["p1_panel_score"])
    }
    neighbor_data = np.load(NEIGHBORS, allow_pickle=False)
    nearest_group = {
        (str(image), int(index)): str(group)
        for image, index, group in zip(
            neighbor_data["test_image"],
            neighbor_data["test_object_index"],
            neighbor_data["test_neighbor_group"],
        )
    }
    if any(key not in p1_score or key not in nearest_group for key in keys):
        raise RuntimeError("P1 score or nearest-neighbor group missing for a scored test panel")

    guard = np.asarray([float(row["claude_mix_score"]) for row in rows], dtype=np.float64)
    incumbent = np.asarray([float(row["combined_rank"]) for row in rows], dtype=np.float64)
    detector = np.asarray([p1_score[key] for key in keys], dtype=np.float64)
    groups = np.asarray([nearest_group[key] for key in keys])
    g04 = groups == "G04"
    if int(g04.sum()) < 100:
        raise RuntimeError("too few G04-neighbor panels for a stable within-group rank")

    detector_rank = np.full(len(keys), 0.5, dtype=np.float64)
    detector_rank[g04] = (rankdata(detector[g04], method="average") - 1.0) / (int(g04.sum()) - 1.0)
    blended = (1.0 - P1_WEIGHT) * incumbent + P1_WEIGHT * detector_rank

    guard_order = np.argsort(-guard, kind="stable")
    core_indices = guard_order[:PROTECT]
    pool_indices = guard_order[:POOL]
    core = {keys[int(i)] for i in core_indices}
    pool = {keys[int(i)] for i in pool_indices}
    eligible = [int(i) for i in pool_indices if keys[int(i)] not in core]

    matched_hotspots = {
        (image, index)
        for image, index in keys
        if base[image][index].get("label") == "hotspot"
    }
    all_color_hotspots = {
        (image, index)
        for image in color_images
        for index, obj in enumerate(base[image])
        if obj.get("label") == "hotspot"
    }
    fixed_unmatched = all_color_hotspots - set(keys)
    if len(all_color_hotspots) != 900 or len(matched_hotspots) != 892 or len(fixed_unmatched) != 8:
        raise RuntimeError(
            f"unexpected color hotspot counts: total={len(all_color_hotspots)}, "
            f"matched={len(matched_hotspots)}, fixed={len(fixed_unmatched)}"
        )
    if len(core) != PROTECT or not core <= matched_hotspots:
        raise RuntimeError("the protected core is not fully present in the current best submission")
    if len(matched_hotspots - core) != 102 or not (matched_hotspots - core) <= pool:
        raise RuntimeError("incumbent labels do not fit the protected core and candidate pool")

    target_outside_core = len(matched_hotspots - core)
    base_ranked = core | {
        keys[i]
        for i in sorted(eligible, key=lambda i: (-incumbent[i], i))[:target_outside_core]
    }
    p1_ranked = core | {
        keys[i]
        for i in sorted(eligible, key=lambda i: (-blended[i], i))[:target_outside_core]
    }
    p1_additions = p1_ranked - base_ranked
    p1_removals = base_ranked - p1_ranked
    if len(p1_additions) != len(p1_removals) or not p1_additions:
        raise RuntimeError("P1 blend did not produce balanced candidate swaps")
    if any(nearest_group[key] != "G04" for key in p1_additions):
        raise RuntimeError("the P1 gate allowed a non-G04-neighbor addition")

    # Keep only detector-supported additions that are not already hot in the
    # user's baseline. Remove the weakest incumbent-ranked non-core hotspots.
    addable = sorted(
        p1_additions - matched_hotspots,
        key=lambda key: (-detector_rank[keys.index(key)], key),
    )
    removable = sorted(
        matched_hotspots - core,
        key=lambda key: (incumbent[keys.index(key)], key),
    )
    if len(addable) < SWAPS or len(removable) < SWAPS:
        raise RuntimeError(f"cannot make {SWAPS} balanced swaps: adds={len(addable)}, removes={len(removable)}")
    chosen_add = addable[:SWAPS]
    chosen_remove = removable[:SWAPS]

    out = copy.deepcopy(base)
    for image, index in chosen_add:
        obj = out[image][index]
        obj["label"] = "hotspot"
        eo_key = image.replace("/IR/", "/EO/")
        has_crack = any(item.get("label") == "crack" for item in base.get(eo_key, []))
        reason_key = "hotspot_eo_crack" if has_crack else "hotspot_eo_ok"
        if reason_key not in reasons:
            raise RuntimeError(f"missing reason template {reason_key}")
        obj["reason"] = reasons[reason_key]
    for image, index in chosen_remove:
        out[image][index]["label"] = "solar_panel"
        out[image][index].pop("reason", None)

    total_hotspots = sum(obj.get("label") == "hotspot" for objects in out.values() for obj in objects)
    color_hotspots = sum(
        obj.get("label") == "hotspot"
        for image in color_images
        for obj in out[image]
    )
    gray_hotspots = sum(
        obj.get("label") == "hotspot"
        for image, objects in out.items()
        if "/IR/image/" in image and image not in color_images
        for obj in objects
    )
    if (total_hotspots, color_hotspots, gray_hotspots) != (1022, 900, 122):
        raise RuntimeError(
            f"hotspot quota changed: total={total_hotspots}, color={color_hotspots}, gray={gray_hotspots}"
        )
    if list(out) != list(base):
        raise RuntimeError("image-key order changed")
    changed = 0
    for image, old_objects in base.items():
        if len(out[image]) != len(old_objects):
            raise RuntimeError(f"object count changed for {image}")
        for index, old in enumerate(old_objects):
            new = out[image][index]
            if new.get("points") != old.get("points"):
                raise RuntimeError(f"polygon geometry changed at {image}/{index}")
            if image not in color_images and new != old:
                raise RuntimeError(f"non-color prediction changed at {image}/{index}")
            if new.get("label") != old.get("label"):
                changed += 1
                if image not in color_images:
                    raise RuntimeError("label changed outside color IR")
    if changed != SWAPS * 2:
        raise RuntimeError(f"expected {SWAPS * 2} changed labels, got {changed}")

    OUT.write_text(
        json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    summary = {
        "candidate": str(OUT),
        "base_submission": str(BASE),
        "base_sha256": sha256(BASE),
        "candidate_sha256": sha256(OUT),
        "current_best_public_score": 0.8798597,
        "candidate_public_score": None,
        "method": "5% PV-HSD-2025 P1 rank blend gated to G04 nearest-neighbor panels; neutral P1 rank elsewhere",
        "checkpoint_revision": "c6ac43a5fd94972dc221ec12b33956a112299d8d",
        "checkpoint_sha256": sha256(ROOT / "cache" / "hf" / "pv_hsd_2025" / "yolov8-p1-weights" / "pvhsd2025-yolov8s-p1.pt"),
        "scored_test_images": len(color_images),
        "scored_color_panels": len(keys),
        "g04_nearest_neighbor_panels": int(g04.sum()),
        "p1_weight": P1_WEIGHT,
        "protected_core": PROTECT,
        "candidate_pool": POOL,
        "p1_rank_candidate_additions": len(p1_additions),
        "p1_rank_candidate_removals": len(p1_removals),
        "applied_partial_swaps": SWAPS,
        "applied_additions_by_nearest_group": dict(Counter(nearest_group[key] for key in chosen_add)),
        "applied_removals_by_nearest_group": dict(Counter(nearest_group[key] for key in chosen_remove)),
        "added_panels": [
            {"image": image, "object_index": index, "p1_score": p1_score[(image, index)]}
            for image, index in chosen_add
        ],
        "removed_panels": [
            {"image": image, "object_index": index, "incumbent_rank": incumbent[keys.index((image, index))]}
            for image, index in chosen_remove
        ],
        "color_hotspots": color_hotspots,
        "gray_hotspots": gray_hotspots,
        "total_hotspots": total_hotspots,
        "changed_label_values": changed,
        "geometry_and_non_color_predictions_preserved": True,
        "oof_proxy": {
            "baseline_true_positives_at_quota": 403,
            "g04_gated_candidate_true_positives_at_quota": 416,
            "delta_true_positives": 13,
            "quota": 1312,
            "scope": "three labeled held-out folds; G04 group receives within-fold P1 rank and other folds use neutral rank 0.5",
            "not_a_leaderboard_score": True,
        },
        "limitations": [
            "Test G04 membership is approximated by nearest-neighbor group, not known scene metadata.",
            "The all-negative training fold was excluded from incumbent fixed-quota OOF; detector high-score tails were observed there, so P1 is gated to G04-like panels.",
            "Only the AIDEA leaderboard can determine whether this JSON beats 0.8798597.",
            "The HF card metadata says Apache-2.0 while card text limits model/data resources to academic research; verify the competition-use terms before using the checkpoint-derived candidate.",
        ],
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
