"""Build a color-IR-only AIDEA candidate from palette-DG scores.

Reads all source/dataset/submission files from C: without modifying them.
Writes the scored predictions, candidate JSON, and build summary under D:.
The existing best submission is used as the base; only pseudo-color IR labels
and their hotspot reasons may change.
"""
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
OUT = Path(__import__("codex_paths").CODEX)
MODEL_DIR = OUT / "models" / "pv_palette_context_dg"
RESULTS = OUT / "results"
sys.path.insert(0, str(WORK))
import hotspot_cls as H

ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
SEEDS = (23, 47, 71)
BASE = RESULTS / "submission_pv_palette_dg_protected790_pool1400.json"
RAW_IN = WORK / "preds_test_tta.json"
POLY_IN = WORK / "preds_test_v2b.json"
CLAUDE_SCORE_IN = WORK / "preds_test_selTC_consq_best.json"
REASONS_IN = WORK / "reasons_TC.json"
PRED_OUT = RESULTS / "preds_test_pv_palette_dg.json"
SUB_OUT = RESULTS / "submission_pv_palette_context_dg_protected790_pool1400.json"
BUILD_OUT = RESULTS / "pv_palette_context_dg_submission_build.json"
BLEND_NEW_WEIGHT = 0.50
PROTECT = 790
POOL = 1400
TEST_HOTSPOT_RATE = 900 / 16377


def iou(a, b):
    try:
        A, B = Polygon(a), Polygon(b)
        if not A.is_valid:
            A = A.buffer(0)
        if not B.is_valid:
            B = B.buffer(0)
        union = A.union(B).area
        return A.intersection(B).area / union if union > 0 else 0.0
    except Exception:
        return 0.0


def assign(A, B, threshold=0.65):
    if not A or not B:
        return {}
    M = np.zeros((len(A), len(B)), dtype=np.float32)
    for x, a in enumerate(A):
        for y, b in enumerate(B):
            M[x, y] = iou(a, b)
    rows, cols = linear_sum_assignment(-M)
    return {int(x): int(y) for x, y in zip(rows, cols) if M[x, y] >= threshold}


def rank01(x):
    x = np.asarray(x)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def predict(model, X, batch=128):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(X), batch):
            xb = torch.from_numpy(np.asarray(X[start:start + batch], dtype=np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).squeeze(1)
            outputs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(outputs) if outputs else np.zeros(0)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to score color panels")
    H.set_crop(64, 96)
    H.set_margin(0.3)
    raw = json.loads(RAW_IN.read_text(encoding="utf-8"))
    poly = json.loads(POLY_IN.read_text(encoding="utf-8"))
    claude_score = json.loads(CLAUDE_SCORE_IN.read_text(encoding="utf-8"))
    reasons = json.loads(REASONS_IN.read_text(encoding="utf-8"))
    original = json.loads(BASE.read_text(encoding="utf-8"))
    sub = copy.deepcopy(original)

    models = []
    for seed in SEEDS:
        path = MODEL_DIR / f"pv_palette_context_dg_all_s{seed}.pt"
        model = H.build_model(ARCH).cuda().eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(model)
    print(f"loaded final ensemble seeds={SEEDS}", flush=True)

    raw_scores = {}
    mix_scores = {}
    color_keys = set()
    processed = 0
    for key, objects in raw.items():
        if "/IR/" not in key or key not in poly or key not in sub:
            continue
        color = [(i, o) for i, o in enumerate(objects)
                 if o.get("color", False) and "hot" in o and len(o.get("points", [])) >= 3]
        if not color:
            continue
        color_keys.add(key)
        # Test images are read-only; normalize their pseudo-color palette to the
        # gray intensity representation used by the labeled training crops.
        img_path = SOURCE / "9_30_test_set" / Path(*key.split("/"))
        gray = H.read_gray(str(img_path))
        polygons = [o["points"] for _, o in color]
        med, std = H.image_stats(gray, polygons)
        X = np.stack([H.make_input(gray, p, med, std) for p in polygons])
        probs = np.mean([predict(m, X) for m in models], axis=0)

        # Match raw and Claude-scored detections to the official submission
        # geometry through the fixed v2 polygons, keeping every source read-only.
        p_objs = poly[key]
        base_objects = sub[key]
        score_objects = claude_score[key]
        r_to_p = assign([o["points"] for _, o in color], [o["points_v2"] for o in p_objs], 0.65)
        score_color = [(i, o) for i, o in enumerate(score_objects)
                       if o.get("color", False) and "mix" in o and len(o.get("points", [])) >= 3]
        s_to_p = assign([o["points"] for _, o in score_color], [o["points_v2"] for o in p_objs], 0.65)
        p_to_s = {pidx: score_color[sidx][1] for sidx, pidx in s_to_p.items()}
        base_ix = [i for i, o in enumerate(base_objects) if o.get("label") in ("solar_panel", "hotspot")]
        b_to_p = assign([base_objects[i]["points"] for i in base_ix],
                        [o["points_v2"] for o in p_objs], 0.65)
        p_to_b = {pidx: base_ix[bidx] for bidx, pidx in b_to_p.items()}

        for pos, (raw_i, raw_obj) in enumerate(color):
            pidx = r_to_p.get(pos)
            if pidx is None or pidx not in p_to_b or pidx not in p_to_s:
                continue
            bi = p_to_b[pidx]
            raw_scores[(key, bi)] = float(probs[pos])
            mix_scores[(key, bi)] = float(p_to_s[pidx]["mix"])
        processed += len(color)
        if len(color_keys) % 40 == 0:
            print(f"processed color images={len(color_keys)}, raw panels={processed}, matched={len(raw_scores)}", flush=True)

    del models
    torch.cuda.empty_cache()
    if not color_keys:
        raise RuntimeError("No pseudo-color IR test images were found")

    candidates = sorted(raw_scores.keys())
    if len(candidates) != len(mix_scores):
        raise RuntimeError("model scores and Claude baseline scores do not align")
    base_rank = rank01([mix_scores[k] for k in candidates])
    model_rank = rank01([raw_scores[k] for k in candidates])
    combined = (1.0 - BLEND_NEW_WEIGHT) * base_rank + BLEND_NEW_WEIGHT * model_rank
    candidate_score = {key: float(score) for key, score in zip(candidates, combined)}

    old_hotspots = [(key, i) for key in color_keys for i, obj in enumerate(sub[key])
                    if obj.get("label") == "hotspot"]
    target = len(old_hotspots)
    if target != 900:
        print(f"notice: base color hotspot count is {target}, expected 900", flush=True)
    if len(candidates) < target:
        raise RuntimeError(f"only {len(candidates)} of {processed} color panels matched; cannot fill {target} hotspots")
    # If a few polygons fail geometric matching, preserve their original labels
    # as fixed decisions and spend the remaining quota only on scored panels.
    fixed_unmatched_hotspots = {(key, i) for key in color_keys
                                for i, obj in enumerate(sub[key])
                                if obj.get("label") == "hotspot" and (key, i) not in candidate_score}
    remaining = target - len(fixed_unmatched_hotspots)
    if remaining < 0 or remaining > len(candidates):
        raise RuntimeError(f"cannot satisfy color hotspot quota {target}; fixed={len(fixed_unmatched_hotspots)}, scored={len(candidates)}")
    selected = set(fixed_unmatched_hotspots)
    base_order = sorted(candidates, key=lambda k: mix_scores[k], reverse=True)
    protect = min(PROTECT, remaining, len(base_order))
    pool = min(POOL, len(base_order))
    available = base_order[protect:pool]
    extra = remaining - protect
    if extra < 0 or extra > len(available):
        raise RuntimeError(f"protected quota cannot be filled from pool: extra={extra}, available={len(available)}")
    selected.update(base_order[:protect])
    selected.update(sorted(available, key=lambda k: candidate_score[k], reverse=True)[:extra])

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

    # Structural invariants: image keys, object counts, all polygon geometry,
    # and every non-color image remain byte-for-byte equivalent as JSON values.
    if list(sub) != list(original):
        raise RuntimeError("image key order changed unexpectedly")
    for key, original_objects in original.items():
        if len(sub[key]) != len(original_objects):
            raise RuntimeError(f"object count changed: {key}")
        for i, old in enumerate(original_objects):
            new = sub[key][i]
            if new.get("points") != old.get("points"):
                raise RuntimeError(f"geometry changed: {key} object {i}")
            if key not in color_keys and new != old:
                raise RuntimeError(f"non-color submission object changed: {key} object {i}")

    output_hotspots = sum(1 for key in color_keys for obj in sub[key] if obj.get("label") == "hotspot")
    if output_hotspots != target:
        raise RuntimeError(f"hotspot quota mismatch: expected {target}, got {output_hotspots}")
    SUB_OUT.write_text(json.dumps(sub, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    pred_rows = [{"image": key, "base_object_index": index,
                  "combined_rank_score": candidate_score[(key, index)],
                  "claude_mix_score": mix_scores[(key, index)],
                  "palette_dg_probability": raw_scores[(key, index)]}
                 for key, index in candidates]
    PRED_OUT.write_text(json.dumps(pred_rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    summary = {
        "candidate": str(SUB_OUT),
        "base_submission": str(BASE),
        "final_model_seeds": list(SEEDS),
        "blend": {"Claude_mix_rank": 1.0 - BLEND_NEW_WEIGHT, "context_dg_rank": BLEND_NEW_WEIGHT},
        "protected_claude_rank_core": protect,
        "reorder_pool_by_blend": pool,
        "color_images": len(color_keys),
        "color_panels_detected": processed,
        "color_panels_matched_and_scored": len(candidates),
        "base_color_hotspots": target,
        "candidate_color_hotspots": output_hotspots,
        "color_label_changes": changes,
        "non_color_predictions_and_all_geometry_preserved": True,
        "source_tree_read_only": str(SOURCE),
        "validation_reference": "OOF synthetic-palette quota evaluation; not an actual color-test score because test labels are unavailable",
    }
    BUILD_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
