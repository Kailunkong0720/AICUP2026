"""Evaluate 90/270-degree rotation TTA on nested pairwise OOF checkpoints."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
sys.path.insert(0, str(WORK))
import hotspot_cls as H  # noqa: E402

ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
FOLD_DIRS = {
    47: "pv_nested_group_pairwise_full_oof",
    48: "pv_nested_group_pairwise_full_oof_seed48",
    49: "pv_nested_group_pairwise_full_oof_seed49",
    51: "pv_nested_group_pairwise_ckptbce_seed51",
}
BASELINE = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
META = RESULTS / "pv_size_conditional_rank_oof_features.npz"
PAIR_FILES = {
    47: RESULTS / "pv_nested_group_pairwise_full_oof_scores.npz",
    48: RESULTS / "pv_nested_group_pairwise_full_oof_seed48_scores.npz",
    49: RESULTS / "pv_nested_group_pairwise_full_oof_seed49_scores.npz",
    51: RESULTS / "pv_nested_group_pairwise_ckptbce_seed51_scores.npz",
}
OUT_JSON = RESULTS / "pv_pairwise_rotation_tta_oof.json"
OUT_NPZ = RESULTS / "pv_pairwise_rotation_tta_oof_scores.npz"
RATE = 900 / 16377
POOL_SHARE = 1400 / 16377
PROTECTED_SHARE = 790 / 900
ALPHA = 0.257
PARTIAL_SWAPS = 17
BATCH = 384


def rank01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return np.full(len(x), 0.5)
    return (rankdata(x, method="average") - 1) / (len(x) - 1)


def predict(model, x: np.ndarray) -> np.ndarray:
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(x), BATCH):
            xb = torch.from_numpy(np.asarray(x[start:start+BATCH], dtype=np.float32)).to("cuda")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(xb).reshape(-1).float()
            values.append(torch.sigmoid(z).cpu().numpy())
    return np.concatenate(values) if values else np.zeros(0, dtype=np.float32)


def select(y, guard, score):
    quota = round(len(y) * RATE)
    core = min(quota, round(quota * PROTECTED_SHARE))
    pool = max(core, min(len(y), round(len(y) * POOL_SHARE)))
    order = np.argsort(-guard, kind="stable")
    base = order[:core]
    available = order[core:pool]
    return np.r_[base, available[np.argsort(-score[available], kind="stable")[:quota-core]]]


def partial_swap(y, guard, incumbent, pair_rank):
    base = select(y, guard, incumbent)
    score = (1 - ALPHA) * incumbent + ALPHA * pair_rank
    full = select(y, guard, score)
    additions = np.setdiff1d(full, base)
    removals = np.setdiff1d(base, full)
    additions = additions[np.argsort(-score[additions], kind="stable")]
    removals = removals[np.argsort(score[removals], kind="stable")]
    chosen = np.r_[np.setdiff1d(base, removals[:PARTIAL_SWAPS]), additions[:PARTIAL_SWAPS]]
    return chosen, score


def metrics(y, folds, selected):
    return {
        "tp": int(y[selected].sum()),
        "quota": int(len(selected)),
        "fold_tp": [int(y[selected[folds[selected] == f]].sum()) for f in (0, 1, 2)],
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for rotation TTA inference")
    torch.set_num_threads(8)
    H.set_crop(64, 96)
    H.set_margin(0)
    cache = np.load(ROOT / "cache" / "pv_color_panel_views_v1.npz", allow_pickle=False)
    x = cache["X_color"].astype(np.float32, copy=False)
    y_all = cache["y"].astype(np.uint8)
    ids = cache["ids"].astype(str)
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))

    base = np.load(BASELINE, allow_pickle=False)
    meta = np.load(META, allow_pickle=False)
    y = base["y"].astype(np.uint8)
    folds = meta["fold_ids"].astype(np.uint8)
    ids_oof = meta["ids"].astype(str)
    if len(ids_oof) != len(y):
        raise RuntimeError("OOF ID and label lengths differ")
    saved_scores = {}
    for seed, path in PAIR_FILES.items():
        saved = np.load(path, allow_pickle=False)
        if not np.array_equal(saved["y"].astype(np.uint8), y) or not np.array_equal(saved["fold_ids"].astype(np.uint8), folds):
            raise RuntimeError(f"stored OOF score order differs for seed {seed}")
        saved_scores[seed] = saved["erm_color_oof"].astype(np.float64)

    names = ("identity", "rot90", "rot270", "rot_mean", "identity_rot_mean")
    by_seed = {seed: {name: [] for name in names} for seed in FOLD_DIRS}
    pooled_y = []
    fold_diagnostics = []
    for fold in (0, 1, 2):
        image_ids = foldmap[str(fold)]
        mask = np.isin(ids, image_ids)
        xf = x[mask]
        yf = y_all[mask]
        ids_f = ids[mask]
        expected = folds == fold
        if not np.array_equal(ids_f, ids_oof[expected]) or not np.array_equal(yf, y[expected]):
            raise RuntimeError(f"fold {fold} cache/OOF alignment mismatch")
        x90 = np.rot90(xf, k=1, axes=(2, 3)).copy()
        x270 = np.rot90(xf, k=3, axes=(2, 3)).copy()
        seed_summaries = []
        for seed, dirname in FOLD_DIRS.items():
            model_dir = MODELS / dirname
            files = list(model_dir.glob(f"erm_fold{fold}_final_epoch*.pt"))
            if len(files) != 1:
                raise RuntimeError(f"expected one final checkpoint for fold {fold}, seed {seed}; found {files}")
            model = H.build_model(ARCH).cuda().eval()
            state = torch.load(files[0], map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            identity_rerun = predict(model, xf)
            rot90 = predict(model, x90)
            rot270 = predict(model, x270)
            identity_saved = saved_scores[seed][expected]
            corr = float(np.corrcoef(identity_rerun, identity_saved)[0, 1])
            identity = identity_saved.astype(np.float32)
            by_seed[seed]["identity"].append(identity)
            by_seed[seed]["rot90"].append(rot90)
            by_seed[seed]["rot270"].append(rot270)
            by_seed[seed]["rot_mean"].append((rot90 + rot270) / 2)
            by_seed[seed]["identity_rot_mean"].append((identity + rot90 + rot270) / 3)
            seed_summaries.append({
                "seed": seed,
                "checkpoint": str(files[0]),
                "identity_vs_saved_oof_corr": corr,
            })
            del model
            torch.cuda.empty_cache()
        pooled_y.append(yf)
        fold_diagnostics.append({"fold": fold, "n": int(len(yf)), "positives": int(yf.sum()), "models": seed_summaries})
        print(json.dumps({"fold": fold, "n": int(len(yf)), "positives": int(yf.sum()), "completed_seeds": list(FOLD_DIRS)}, ensure_ascii=False), flush=True)

    if not np.array_equal(np.concatenate(pooled_y), y):
        raise RuntimeError("pooled rotation-TTA labels do not align with OOF labels")

    # Retain both policies: historical OOF combines within-fold seed ranks,
    # while the test submission code averages probabilities before ranking.
    raw_by_seed = {seed: {name: np.concatenate(by_seed[seed][name]) for name in names}
                   for seed in FOLD_DIRS}

    def fold_rank(raw):
        rank = np.empty_like(raw, dtype=np.float64)
        for f in (0, 1, 2):
            mask = folds == f
            rank[mask] = rank01(raw[mask])
        return rank

    seed_ranks = {seed: {name: fold_rank(raw_by_seed[seed][name]) for name in names}
                  for seed in FOLD_DIRS}
    rank_ensemble = {
        name: np.mean([seed_ranks[s][name] for s in FOLD_DIRS], axis=0)
        for name in names
    }
    probability_mean_rank = {
        name: fold_rank(np.mean([raw_by_seed[s][name] for s in FOLD_DIRS], axis=0))
        for name in names
    }

    guard = base["claude_rank"].astype(np.float64)
    incumbent = base["incumbent_rank"].astype(np.float64)
    policy = {}

    def add_policy(name, scores, reference_tp):
        candidate_selected, _ = partial_swap(y, guard, incumbent, scores)
        per_fold = []
        for f in (0, 1, 2):
            m = folds == f
            order = np.argsort(-scores[m], kind="stable")
            y_ranked = y[m][order]
            per_fold.append({
                "fold": f,
                "panels": int(m.sum()),
                "positives": int(y[m].sum()),
                "ap": float((np.cumsum(y_ranked) / np.arange(1, m.sum()+1) * y_ranked).sum() / max(int(y[m].sum()), 1)),
            })
        selection_metric = metrics(y, folds, candidate_selected)
        policy[name] = {
            "selection": selection_metric,
            "delta_tp_vs_matching_identity": int(selection_metric["tp"] - reference_tp),
            "fold_ap": per_fold,
        }

    reference_selected, _ = partial_swap(y, guard, incumbent, rank_ensemble["identity"])
    rank_reference = metrics(y, folds, reference_selected)
    prob_reference_selected, _ = partial_swap(y, guard, incumbent, probability_mean_rank["identity"])
    probability_reference = metrics(y, folds, prob_reference_selected)
    for name in names:
        add_policy(f"mean_seed_ranks/{name}", rank_ensemble[name], rank_reference["tp"])
        add_policy(f"mean_probabilities/{name}", probability_mean_rank[name], probability_reference["tp"])

    seed_policy = {}
    for seed in FOLD_DIRS:
        selected_identity, _ = partial_swap(y, guard, incumbent, seed_ranks[seed]["identity"])
        baseline_tp = metrics(y, folds, selected_identity)["tp"]
        seed_policy[str(seed)] = {}
        for name in ("rot90", "rot270", "identity_rot_mean"):
            selected_variant, _ = partial_swap(y, guard, incumbent, seed_ranks[seed][name])
            seed_policy[str(seed)][name] = {
                "selection": metrics(y, folds, selected_variant),
                "delta_tp_vs_seed_identity": int(metrics(y, folds, selected_variant)["tp"] - baseline_tp),
            }

    # Match the stored seed-47 OOF predictions against identity inference. This
    # catches checkpoint or crop-cache mismatch before interpreting TTA deltas.
    identity_seed47 = raw_by_seed[47]["identity"]
    identity_corr = float(np.corrcoef(identity_seed47, saved_scores[47])[0, 1])
    if identity_corr < 0.999:
        raise RuntimeError(f"identity predictions do not reproduce seed-47 OOF scores: r={identity_corr:.6f}")

    output = {
        "method": "90/270-degree rotation test-time augmentation on four nested group-held-out pairwise BCE checkpoints; fixed alpha 0.257, 17 partial swaps, 790 protected core, 1,400 pool",
        "n": int(len(y)),
        "positives": int(y.sum()),
        "seeds": list(FOLD_DIRS),
        "identity_seed47_oof_correlation": identity_corr,
        "reference_identity_mean_seed_ranks": rank_reference,
        "reference_identity_mean_probabilities": probability_reference,
        "policies": policy,
        "per_seed_stability": seed_policy,
        "folds": fold_diagnostics,
        "limitations": [
            "the classifier OOF covers three positive-containing folds, not the negative-only fourth fold",
            "rotation TTA is an inference-only ablation and cannot guarantee leaderboard gains",
        ],
    }
    OUT_JSON.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_arrays = {f"mean_seed_ranks_{k}": v.astype(np.float32) for k, v in rank_ensemble.items()}
    save_arrays.update({f"mean_probabilities_{k}": v.astype(np.float32) for k, v in probability_mean_rank.items()})
    np.savez_compressed(OUT_NPZ, y=y, fold_ids=folds, **save_arrays)
    print(json.dumps({"reference_rank_mean": rank_reference, "reference_probability_mean": probability_reference, "policies": {k: v["selection"] for k, v in policy.items()}, "per_seed_stability": seed_policy, "identity_corr": identity_corr, "saved": str(OUT_JSON)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
