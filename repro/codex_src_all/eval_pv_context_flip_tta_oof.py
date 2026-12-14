from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "pv_palette_context_dg"
sys.path.insert(0, str(WORK))
import hotspot_cls as H


RATE = 900 / 16377
PROTECT_SHARE = 790 / 900
POOL_SHARE = 1400 / 16377
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"


def rank01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def predict(model, x: np.ndarray, batch: int = 384) -> np.ndarray:
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(x), batch):
            xb = torch.from_numpy(np.asarray(x[start:start + batch], dtype=np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(xb).squeeze(1)
            result.append(torch.sigmoid(z.float()).cpu().numpy())
    return np.concatenate(result) if result else np.zeros(0, dtype=np.float32)


def protected_quota(y: np.ndarray, baseline: np.ndarray, candidate: np.ndarray, alpha: float) -> dict:
    k = max(1, round(len(y) * RATE))
    core = min(k, round(k * PROTECT_SHARE))
    pool = max(core, min(len(y), round(len(y) * POOL_SHARE)))
    order = np.argsort(-baseline, kind="stable")
    available = order[core:pool]
    combo = (1 - alpha) * baseline + alpha * candidate
    selected = np.r_[order[:core], available[np.argsort(-combo[available], kind="stable")[:k - core]]]
    tp = int(y[selected].sum())
    return {"tp": tp, "quota": k, "f1": float(2 * tp / (k + y.sum()))}


def main() -> None:
    H.set_crop(64, 96)
    H.set_margin(0.3)
    # Match the exact 30%-margin crop cache used by the OOF trainer.
    base = np.load(ROOT / "cache" / "pv_color_panel_context_m30_v1.npz", allow_pickle=False)
    x = base["X_color"].astype(np.float32, copy=False)
    y = base["y"].astype(np.uint8)
    ids = base["ids"].astype(str)
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    pooled = {"identity": [], "hflip": [], "vflip": [], "hvflip": []}
    pooled_y = []
    summaries = []
    for fold in ("0", "1", "2"):
        mask = np.isin(ids, foldmap[fold])
        ids_fold = ids[mask]
        y_fold = y[mask]
        old = np.load(RESULTS / f"pv_palette_context_dg_f{fold}_s23_oof_scores.npz", allow_pickle=False)
        if not np.array_equal(ids_fold, old["ids"].astype(str)) or not np.array_equal(y_fold, old["y"].astype(np.uint8)):
            raise RuntimeError(f"OOF row alignment error in fold {fold}")
        model = H.build_model(ARCH).cuda().eval()
        state = torch.load(MODELS / f"pv_palette_context_dg_f{fold}_s23_bestap.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        xf = x[mask]
        pred = {"identity": predict(model, xf)}
        pred["hflip"] = predict(model, np.flip(xf, axis=3).copy())
        pred["vflip"] = predict(model, np.flip(xf, axis=2).copy())
        pred["hvflip"] = predict(model, np.flip(np.flip(xf, axis=2), axis=3).copy())
        # Check the re-run identity scores against the original OOF inference.
        identity_corr = float(np.corrcoef(pred["identity"], old["context_score"])[0, 1])
        if identity_corr < 0.999:
            raise RuntimeError(f"identity inference mismatch in fold {fold}: r={identity_corr:.6f}")
        pooled_y.append(y_fold)
        ranks = {key: rank01(value) for key, value in pred.items()}
        pooled["identity"].append(rank01(old["context_score"]))
        pooled["hflip"].append(rank01((pred["identity"] + pred["hflip"]) / 2))
        pooled["vflip"].append(rank01((pred["identity"] + pred["vflip"]) / 2))
        pooled["hvflip"].append(rank01(np.mean(list(pred.values()), axis=0)))
        summaries.append({"fold": fold, "n": len(y_fold), "positives": int(y_fold.sum()), "identity_score_corr": identity_corr})
        print(json.dumps(summaries[-1]), flush=True)
        del model
        torch.cuda.empty_cache()

    y_all = np.concatenate(pooled_y)
    q = np.load(RESULTS / "pv_palette_context_dg_quota_oof_ranks.npz", allow_pickle=False)
    if not np.array_equal(y_all, q["y"].astype(np.uint8)):
        raise RuntimeError("pooled labels/order do not match fixed-quota baseline")
    baseline = q["claude_rank"].astype(np.float64)
    identity = np.concatenate(pooled["identity"])
    out = {
        "method": "horizontal, vertical, and combined flip test-time augmentation on held-out context-model folds",
        "validation": "group-held-out pseudo-color OOF; pooled global fixed quota; protect 790/900 and reorder within pool 1400/16377",
        "n": len(y_all),
        "positives": int(y_all.sum()),
        "baseline_context_blend_50pct": protected_quota(y_all, baseline, identity, 0.5),
        "folds": summaries,
        "global_quota_blends": {},
    }
    for tag in ("hflip", "vflip", "hvflip"):
        values = np.concatenate(pooled[tag])
        out["global_quota_blends"][tag] = {str(alpha): protected_quota(y_all, baseline, values, alpha) for alpha in (0.25, 0.5, 0.75, 1.0)}
    (RESULTS / "pv_palette_context_flip_tta_oof.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS / "pv_palette_context_flip_tta_oof_ranks.npz", y=y_all, claude_rank=baseline, identity_rank=identity, hflip_rank=np.concatenate(pooled["hflip"]), vflip_rank=np.concatenate(pooled["vflip"]), hvflip_rank=np.concatenate(pooled["hvflip"]))
    print(json.dumps({"saved": str(RESULTS / "pv_palette_context_flip_tta_oof.json"), "baseline": out["baseline_context_blend_50pct"], "blends": out["global_quota_blends"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
