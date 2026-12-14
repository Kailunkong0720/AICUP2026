"""Screen test-fitted palette-index inversion on existing group-held-out models.

This is inference-only: existing held-out palette-DG checkpoints and the
current training labels are unchanged. OOF covers folds 0-2; the negative-only
fold 3 is reported separately and is not included in global quota claims.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
LABEL_DIR = SOURCE / "9_16_train_set" / "train" / "IR" / "label"
IMAGE_DIR = SOURCE / "9_16_train_set" / "train" / "IR" / "image"
MODEL_DIR = ROOT / "models" / "pv_palette_dg"
CURVE_PATH = ROOT / "cache" / "test_ir_palette_curve.npy"
CURVE_VIEW_CACHE = ROOT / "cache" / "pv_test_curve_views_win32_235_q95.npz"
BASE_FILE = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
META_FILE = RESULTS / "pv_size_conditional_rank_oof_features.npz"
PAIR_FILES = (
    RESULTS / "pv_nested_group_pairwise_full_oof_scores.npz",
    RESULTS / "pv_nested_group_pairwise_full_oof_seed48_scores.npz",
    RESULTS / "pv_nested_group_pairwise_full_oof_seed49_scores.npz",
    RESULTS / "pv_nested_group_pairwise_ckptbce_seed51_scores.npz",
)
OUT_JSON = RESULTS / "pv_palette_inverse_oof.json"
OUT_NPZ = RESULTS / "pv_palette_inverse_oof_scores.npz"
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
ALPHA = 0.257
KEEP_SWAPS = 17
RATE = 900 / 16377
POOL_SHARE = 1400 / 16377
CORE_SHARE = 790 / 900

sys.path.insert(0, str(WORK))
import hotspot_cls as H  # noqa: E402


def rank01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return np.full(len(x), 0.5, dtype=np.float64)
    return (rankdata(x, method="average") - 1) / (len(x) - 1)


def predict(model: torch.nn.Module, x: np.ndarray, batch: int = 384) -> np.ndarray:
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(x), batch):
            xb = torch.from_numpy(np.asarray(x[start : start + batch], dtype=np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).reshape(-1).float()
            out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def build_curve_views(ids: np.ndarray, curve: np.ndarray, tree: cKDTree) -> tuple[np.ndarray, np.ndarray]:
    """Render held-out grayscale frames through the test curve and make both inputs."""
    current = np.empty((len(ids), 3, 96, 64), dtype=np.float16)
    inverse = np.empty_like(current)
    cursor = 0
    for label_path in sorted(LABEL_DIR.glob("*.json")):
        image_id = label_path.stem
        rows = np.flatnonzero(ids == image_id)
        if not len(rows):
            continue
        if rows[0] != cursor or not np.array_equal(rows, np.arange(cursor, cursor + len(rows))):
            raise RuntimeError(f"non-contiguous or unexpected source order at {image_id}")
        annotations = json.loads(label_path.read_text(encoding="utf-8"))
        shapes = [s for s in annotations["shapes"] if len(s.get("points", [])) >= 3]
        if len(shapes) != len(rows):
            raise RuntimeError(f"panel count mismatch for {image_id}: {len(shapes)} vs {len(rows)}")
        bgr = cv2.imdecode(np.fromfile(IMAGE_DIR / f"{image_id}.jpg", dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(IMAGE_DIR / f"{image_id}.jpg")
        gray_source = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        fg = gray_source > 10
        lo, hi = np.percentile(gray_source[fg], [1, 99.5]) if int(fg.sum()) > 100 else (0.0, 255.0)
        source_idx = np.clip((gray_source.astype(np.float32) - lo) / (hi - lo + 1e-6) * (235 - 32) + 32,
                             0, 255).astype(np.uint8)
        rgb_render = curve[source_idx].copy()
        rgb_render[~fg] = 0
        pseudo_bgr = rgb_render[..., ::-1].round().clip(0, 255).astype(np.uint8)
        ok, encoded = cv2.imencode(".jpg", pseudo_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError(f"JPEG render failed for {image_id}")
        pseudo_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

        # Existing test preprocessing: RGB pseudo-colour -> luminance -> robust gray range.
        current_gray = cv2.cvtColor(H.normalize_ir(pseudo_bgr), cv2.COLOR_BGR2GRAY)

        # Candidate preprocessing: project each RGB pixel onto the fitted palette curve.
        rgb = pseudo_bgr[..., ::-1]
        flat = rgb.reshape(-1, 3).astype(np.float32)
        index = np.empty(len(flat), dtype=np.uint8)
        for start in range(0, len(flat), 100_000):
            _, ix = tree.query(flat[start : start + 100_000], k=1, workers=-1)
            index[start : start + len(ix)] = ix.astype(np.uint8)
        index = index.reshape(rgb.shape[:2])
        vals = index[fg]
        idx_lo, idx_hi = np.percentile(vals, [1, 99.5]) if vals.size > 100 else (0.0, 255.0)
        inverse_gray = np.clip((index.astype(np.float32) - idx_lo) / (idx_hi - idx_lo + 1e-6) * 170 + 50,
                               0, 255).astype(np.uint8)
        current_gray[~fg] = 0
        inverse_gray[~fg] = 0
        polys = [s["points"] for s in shapes]
        current_med, current_std = H.image_stats(current_gray, polys)
        inverse_med, inverse_std = H.image_stats(inverse_gray, polys)
        for offset, shape in enumerate(shapes):
            current[cursor + offset] = H.make_input(current_gray, shape["points"], current_med, current_std).astype(np.float16)
            inverse[cursor + offset] = H.make_input(inverse_gray, shape["points"], inverse_med, inverse_std).astype(np.float16)
        cursor += len(rows)
    if cursor != len(ids):
        raise RuntimeError(f"constructed {cursor}/{len(ids)} transformed-view rows")
    return current, inverse


def policy_select(y: np.ndarray, guard: np.ndarray, incumbent: np.ndarray,
                  pair_rank: np.ndarray) -> tuple[np.ndarray, dict]:
    n = len(y)
    quota = round(n * RATE)
    core = min(quota, round(quota * CORE_SHARE))
    pool = max(core, min(n, round(n * POOL_SHARE)))
    guard_order = np.argsort(-guard, kind="stable")
    protected = guard_order[:core]
    available = guard_order[core:pool]
    base = np.r_[protected, available[np.argsort(-incumbent[available], kind="stable")[: quota - core]]]
    combined = (1 - ALPHA) * incumbent + ALPHA * pair_rank
    full = np.r_[protected, available[np.argsort(-combined[available], kind="stable")[: quota - core]]]
    additions = np.setdiff1d(full, base)
    removals = np.setdiff1d(base, full)
    if len(additions) != len(removals):
        raise RuntimeError("pairwise swaps are unbalanced")
    additions = additions[np.argsort(-combined[additions], kind="stable")]
    removals = removals[np.argsort(combined[removals], kind="stable")]
    k = min(KEEP_SWAPS, len(additions))
    selected = np.r_[np.setdiff1d(base, removals[:k]), additions[:k]]
    return selected, {"quota": int(quota), "protected_core": int(core), "pool": int(pool),
                      "available_swaps": int(len(additions)), "applied_partial_swaps": int(k)}


def selected_metrics(y: np.ndarray, folds: np.ndarray, selected: np.ndarray) -> dict:
    return {"tp": int(y[selected].sum()), "quota": int(len(selected)),
            "fold_tp": [int(y[selected[folds[selected] == f]].sum()) for f in (0, 1, 2)]}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    H.set_crop(64, 96)
    H.set_margin(0)
    cache = np.load(ROOT / "cache" / "pv_color_panel_views_v1.npz", allow_pickle=False)
    x_legacy = cache["X_color"].astype(np.float32)
    y_all = cache["y"].astype(np.uint8)
    ids = cache["ids"].astype(str)
    x_gray, y_gray, ids_gray = H.load_dataset()
    if not np.array_equal(y_gray.astype(np.uint8), y_all) or not np.array_equal(ids_gray.astype(str), ids):
        raise RuntimeError("gray and synthetic-color cache are misaligned")
    x_gray = x_gray.astype(np.float32)
    curve = np.load(CURVE_PATH).astype(np.float32)
    tree = cKDTree(curve)
    if CURVE_VIEW_CACHE.is_file():
        views = np.load(CURVE_VIEW_CACHE, allow_pickle=False)
        if not np.array_equal(views["ids"].astype(str), ids):
            raise RuntimeError("cached palette-curve view order does not match labels")
        x_current16, x_inverse16 = views["current"], views["inverse"]
    else:
        x_current16, x_inverse16 = build_curve_views(ids, curve, tree)
        np.savez_compressed(CURVE_VIEW_CACHE, ids=ids, current=x_current16, inverse=x_inverse16)
    x_current = x_current16.astype(np.float32)
    x_inverse = x_inverse16.astype(np.float32)
    base = np.load(BASE_FILE, allow_pickle=False)
    meta = np.load(META_FILE, allow_pickle=False)
    y = base["y"].astype(np.uint8)
    folds = meta["fold_ids"].astype(np.uint8)
    if not np.array_equal(meta["y"].astype(np.uint8), y):
        raise RuntimeError("OOF labels and fold metadata differ")
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    pooled_y, pooled_current, pooled_inverse, pooled_legacy = [], [], [], []
    fold_rows = []
    for fold in (0, 1, 2):
        mask = np.isin(ids, foldmap[str(fold)])
        y_fold = y_all[mask]
        if not np.array_equal(y_fold, y[folds == fold]):
            raise RuntimeError(f"fold {fold}: score row order does not match saved OOF")
        model_path = MODEL_DIR / f"pv_palette_dg_f{fold}_s23_bestap.pt"
        model = H.build_model(ARCH).cuda().eval()
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True), strict=True)
        current = predict(model, x_current[mask])
        inverse = predict(model, x_inverse[mask])
        legacy = predict(model, x_legacy[mask])
        gray = predict(model, x_gray[mask])
        current_rank, inv_rank, legacy_rank = rank01(current), rank01(inverse), rank01(legacy)
        fold_rows.append({
            "fold": fold, "n": int(mask.sum()), "positives": int(y_fold.sum()),
            "current_luminance_ap": float(average_precision_score(y_fold, current)),
            "inverse_lut_ap": float(average_precision_score(y_fold, inverse)),
            "raw_gray_ap": float(average_precision_score(y_fold, gray)),
            "current_luminance_quota_tp": int(y_fold[np.argsort(-current, kind="stable")[:round(len(y_fold)*RATE)]].sum()),
            "inverse_lut_quota_tp": int(y_fold[np.argsort(-inverse, kind="stable")[:round(len(y_fold)*RATE)]].sum()),
            "legacy_cache_ap": float(average_precision_score(y_fold, legacy)),
            "current_vs_inverse_rank_correlation": float(np.corrcoef(current_rank, inv_rank)[0, 1]),
            "inverse_vs_raw_gray_feature_correlation_by_channel": [
                float(np.corrcoef(x_inverse[mask, ch].reshape(-1), x_gray[mask, ch].reshape(-1))[0, 1])
                for ch in range(3)
            ],
            "best_epoch": json.loads((RESULTS / f"pv_palette_dg_f{fold}_s23.json").read_text(encoding="utf-8"))["best_epoch"],
        })
        pooled_y.append(y_fold)
        pooled_current.append(current_rank)
        pooled_inverse.append(inv_rank)
        pooled_legacy.append(legacy_rank)
        print(json.dumps({"fold": fold, **fold_rows[-1]}, ensure_ascii=False), flush=True)
        del model
        torch.cuda.empty_cache()

    y_all_oof = np.concatenate(pooled_y)
    current_rank = np.concatenate(pooled_current)
    inv_rank = np.concatenate(pooled_inverse)
    legacy_rank = np.concatenate(pooled_legacy)
    guard = base["claude_rank"].astype(np.float64)
    saved_incumbent = base["incumbent_rank"].astype(np.float64)
    folds_oof = folds
    current_incumbent = np.empty_like(saved_incumbent)
    new_incumbent = np.empty_like(saved_incumbent)
    for fold in (0, 1, 2):
        m = folds_oof == fold
        current_incumbent[m] = rank01(0.75 * guard[m] + 0.25 * current_rank[m])
        new_incumbent[m] = rank01(0.75 * guard[m] + 0.25 * inv_rank[m])

    pair_scores = []
    for path in PAIR_FILES:
        d = np.load(path, allow_pickle=False)
        if not np.array_equal(d["y"].astype(np.uint8), y):
            raise RuntimeError(f"pairwise labels mismatch: {path.name}")
        pair_scores.append(d["erm_color_oof"].astype(np.float64))
    seed_ranks = np.empty((len(pair_scores), len(y)), dtype=np.float64)
    for fold in (0, 1, 2):
        m = folds_oof == fold
        for i, raw in enumerate(pair_scores):
            seed_ranks[i, m] = rank01(raw[m])
    pair_rank = seed_ranks.mean(axis=0)
    saved_set, policy = policy_select(y, guard, saved_incumbent, pair_rank)
    current_set, _ = policy_select(y, guard, current_incumbent, pair_rank)
    inverse_set, _ = policy_select(y, guard, new_incumbent, pair_rank)
    saved_metric = selected_metrics(y, folds_oof, saved_set)
    current_metric = selected_metrics(y, folds_oof, current_set)
    inverse_metric = selected_metrics(y, folds_oof, inverse_set)
    result = {
        "method": "test-fitted RGB palette curve inversion, applied to existing pseudo-color validation images and scored with unchanged held-out palette-DG checkpoints",
        "model": ARCH,
        "folds": fold_rows,
        "pooled_panel_ap": {
            "current_luminance_curve_view": float(average_precision_score(y, current_rank)),
            "inverse_lut_view": float(average_precision_score(y, inv_rank)),
            "legacy_cached_view": float(average_precision_score(y, legacy_rank)),
        },
        "exact_incumbent_policy_replay": {
            "base_policy": "protected 790 / pool 1400 on the 75/25 Claude+palette-DG incumbent, then retain the strongest 17 model-supported pairwise swaps",
            "pairwise_oof_seeds": [47, 48, 49, 51],
            "pairwise_blend_alpha": ALPHA,
            "policy": policy,
            "saved_incumbent_selection": saved_metric,
            "current_luminance_simulation_selection": current_metric,
            "inverse_palette_selection": inverse_metric,
            "delta_tp_vs_saved_incumbent": inverse_metric["tp"] - saved_metric["tp"],
            "delta_tp_vs_matched_current_luminance_simulation": inverse_metric["tp"] - current_metric["tp"],
            "saved_incumbent_fold_tp": saved_metric["fold_tp"],
            "current_luminance_fold_tp": current_metric["fold_tp"],
            "inverse_fold_tp": inverse_metric["fold_tp"],
        },
        "limitations": [
            "OOF uses the existing three positive-bearing held-out folds; 2,823 panels in negative-only fold 3 are not scored by this group-OOF model set.",
            "The existing model checkpoints were trained on the current synthetic palette view; this is an inference-time preprocessing screen, not a retrained inverse-LUT model.",
            "OOF ranks are a local proxy and cannot establish the AIDEA score.",
        ],
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(OUT_NPZ, y=y, fold_ids=folds_oof,
                        current_palette_rank=current_rank.astype(np.float32),
                        inverse_palette_rank=inv_rank.astype(np.float32),
                        legacy_palette_rank=legacy_rank.astype(np.float32),
                        pairwise_rank=pair_rank.astype(np.float32),
                        saved_incumbent_rank=saved_incumbent.astype(np.float32),
                        current_incumbent_rank=current_incumbent.astype(np.float32),
                        inverse_incumbent_rank=new_incumbent.astype(np.float32))
    print(json.dumps({"policy": policy, "saved_incumbent": saved_metric,
                      "current_luminance": current_metric,
                      "inverse_palette": inverse_metric,
                      "delta_tp_vs_saved": inverse_metric["tp"] - saved_metric["tp"],
                      "delta_tp_vs_current_luminance": inverse_metric["tp"] - current_metric["tp"],
                      "output": str(OUT_JSON)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    from sklearn.metrics import average_precision_score
    main()
