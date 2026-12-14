"""Test whether context features add value while retaining the incumbent palette-DG rank."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
sys.path.insert(0, str(WORK))
import hotspot_cls as H

ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
RATE = 900 / 16377
CORE_SHARE = 790 / 900
POOL_SHARE = 1400 / 16377


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def predict(model, x, batch=384):
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(x), batch):
            xb = torch.from_numpy(np.asarray(x[start:start + batch], dtype=np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(xb).squeeze(1)
            out.append(torch.sigmoid(z.float()).cpu().numpy())
    return np.concatenate(out)


def score_policy(y, baseline, candidate, beta, fold_ids):
    k = max(1, round(len(y) * RATE))
    core = min(k, round(k * CORE_SHARE))
    pool = max(core, min(len(y), round(len(y) * POOL_SHARE)))
    order = np.argsort(-baseline, kind="stable")
    available = order[core:pool]
    score = (1 - beta) * baseline + beta * candidate
    selected = np.r_[order[:core], available[np.argsort(-score[available], kind="stable")[:k - core]]]
    tp = int(y[selected].sum())
    fold_tp = [int(y[selected][np.isin(selected, np.flatnonzero(fold_ids == f))].sum()) for f in range(3)]
    return {"tp": tp, "quota": k, "f1": float(2 * tp / (k + y.sum())), "fold_tp": fold_tp}


def main():
    H.set_crop(64, 96)
    H.set_margin(0)
    cache = np.load(ROOT / "cache" / "pv_color_panel_views_v1.npz", allow_pickle=False)
    x = cache["X_color"].astype(np.float32, copy=False)
    y = cache["y"].astype(np.uint8)
    ids = cache["ids"].astype(str)
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    pooled_y, pooled_old, pooled_context = [], [], []
    fold_rows = []
    for fold in ("0", "1", "2"):
        mask = np.isin(ids, foldmap[fold])
        ident = ids[mask]
        yy = y[mask]
        ctx = np.load(RESULTS / f"pv_palette_context_dg_f{fold}_s23_oof_scores.npz", allow_pickle=False)
        if not np.array_equal(ident, ctx["ids"].astype(str)) or not np.array_equal(yy, ctx["y"].astype(np.uint8)):
            raise RuntimeError(f"fold {fold} OOF alignment mismatch")
        model_path = ROOT / "models" / "pv_palette_dg" / f"pv_palette_dg_f{fold}_s23_bestap.pt"
        model = H.build_model(ARCH).cuda().eval()
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True), strict=True)
        old_prob = predict(model, x[mask])
        old_rank = rank01(old_prob)
        context_rank = rank01(ctx["context_score"])
        pooled_y.append(yy)
        pooled_old.append(old_rank)
        pooled_context.append(context_rank)
        row = {"fold": fold, "n": len(yy), "positives": int(yy.sum())}
        fold_rows.append(row)
        print(json.dumps({"fold": fold, "n": len(yy), "positives": int(yy.sum()), "inference_rows": len(old_prob)}), flush=True)
        del model
        torch.cuda.empty_cache()

    y_all = np.concatenate(pooled_y)
    old_rank_all = np.concatenate(pooled_old)
    context_rank_all = np.concatenate(pooled_context)
    quota = np.load(RESULTS / "pv_palette_context_dg_quota_oof_ranks.npz", allow_pickle=False)
    base_rank = quota["claude_rank"].astype(np.float64)
    if not np.array_equal(y_all, quota["y"].astype(np.uint8)):
        raise RuntimeError("pooled labels/order mismatch")
    fold_ids = np.concatenate([np.full(len(v), i, dtype=np.uint8) for i, v in enumerate(pooled_y)])
    incumbent = rank01(0.75 * base_rank + 0.25 * old_rank_all)
    result = {
        "method": "retain existing 75/25 specialist+palette-DG incumbent rank, then add a small context-DG rank perturbation",
        "n": len(y_all), "positives": int(y_all.sum()), "folds": fold_rows,
        "incumbent_75_25": score_policy(y_all, base_rank, incumbent, 1.0, fold_ids),
        "context_added_to_incumbent": {str(beta): score_policy(y_all, base_rank, (1 - beta) * incumbent + beta * context_rank_all, 1.0, fold_ids) for beta in (0.05, 0.1, 0.2, 0.3, 0.5)},
        "validation": "group-held-out pseudo-color OOF; pooled fixed quota with protected 790 core and 1400 pool; compare to incumbent policy",
        "note": "Rank alignment and global transfer to leaderboard remain unverified; OOF is a proxy only.",
    }
    (RESULTS / "pv_palette_incumbent_plus_context_oof.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz", y=y_all, claude_rank=base_rank, incumbent_rank=incumbent, context_rank=context_rank_all)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
