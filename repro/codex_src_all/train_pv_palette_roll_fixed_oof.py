"""Paired no-roll vs +/-5-degree camera-roll ablation with a fixed schedule.

Each held-out acquisition group is excluded from training. Both variants train
on every image in the other groups for the same predeclared 12-epoch schedule;
no outer-fold metric is used for checkpoint or epoch selection. All outputs are
written under D:\\codextaiyang, while the AIDEA source tree remains read-only.
"""
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import train_pv_palette_context_dg as base


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE_WORK = Path(__import__("codex_paths").AICUP) / "work"
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "pv_palette_roll_fixed_oof"
LOG = ROOT / "logs" / "pv_palette_roll_fixed_oof.log"
OUTER_FOLDS = ("0", "1", "2")
SEED = 23
ROLL_DEGREES = 5.0
EPOCHS = 12
BLEND_ALPHA = 0.05

for folder in (RESULTS, MODELS, LOG.parent):
    folder.mkdir(parents=True, exist_ok=True)


def log(message):
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def rotate_small(x, angle):
    _, h, w = x.shape
    matrix = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(angle), 1.0)
    out = np.empty_like(x, dtype=np.float32)
    for c in range(x.shape[0]):
        out[c] = cv2.warpAffine(
            x[c].astype(np.float32, copy=False), matrix, (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
        )
    return out


def fit_variant(outer_fold, variant, Xg, Xc, y, ids, train_idx, val_idx):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    roll_rng = np.random.default_rng(SEED + 50000 + int(outer_fold))

    H = base.H
    H.AUG_EXTRA = "blur,shift,contrast,zoom,sharp"
    model = H.build_model(base.ARCH).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=base.LR * 0.3, weight_decay=0.01)
    steps = math.ceil(len(train_idx) / base.BASE_BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=base.LR, total_steps=EPOCHS * steps)
    pos_n = int(y[train_idx].sum())
    neg_n = int(len(train_idx) - pos_n)
    pos_w = torch.tensor([neg_n / max(pos_n, 1) / 4.0], device="cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    weights = np.where(y[train_idx] == 1, 8.0, 1.0).astype(np.float64)
    weights /= weights.sum()

    log(f"outer={outer_fold} variant={variant} train={len(train_idx)} train_pos={pos_n} val={len(val_idx)} val_pos={int(y[val_idx].sum())} fixed_epochs={EPOCHS}")
    history = []
    for epoch in range(EPOCHS):
        model.train()
        chosen = np.random.choice(train_idx, size=len(train_idx), replace=True, p=weights)
        total = 0.0
        for start in range(0, len(chosen), base.BASE_BATCH):
            ix = chosen[start:start + base.BASE_BATCH]
            xg, xc = [], []
            for sample in ix:
                gx = base.augment_view(Xg[sample])
                cx = base.augment_view(Xc[sample])
                if variant == "roll5":
                    angle = roll_rng.uniform(-ROLL_DEGREES, ROLL_DEGREES)
                    gx = rotate_small(gx, angle)
                    cx = rotate_small(cx, angle)
                xg.append(gx)
                xc.append(cx)
            xb = torch.from_numpy(np.concatenate([np.stack(xg), np.stack(xc)])).to("cuda")
            yb0 = torch.from_numpy(y[ix].astype(np.float32)).to("cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).squeeze(1).float()
            lg, lc = logits[:len(ix)], logits[len(ix):]
            supervised = 0.5 * (loss_fn(lg, yb0) + loss_fn(lc, yb0))
            consistency = F.smooth_l1_loss(torch.sigmoid(lg), torch.sigmoid(lc))
            loss = supervised + base.CONSISTENCY_WEIGHT * consistency
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(ix)
        row = {"epoch": epoch + 1, "loss": total / len(chosen)}
        history.append(row)
        log(json.dumps({"outer": outer_fold, "variant": variant, **row}, ensure_ascii=False))

    stem = f"pv_palette_roll_fixed_oof_f{outer_fold}_{variant}_s{SEED}"
    torch.save(model.state_dict(), MODELS / f"{stem}.pt")
    pred_outer_color = base.model_predict(model, Xc[val_idx])
    pred_outer_gray = base.model_predict(model, Xg[val_idx])
    out = {
        "outer_fold": outer_fold, "variant": variant, "seed": SEED,
        "epochs": EPOCHS, "checkpoint_policy": "fixed final epoch; no outer/inner metric selection",
        "outer_color": base.score_metrics(y[val_idx], pred_outer_color, ids[val_idx]),
        "outer_gray": base.score_metrics(y[val_idx], pred_outer_gray, ids[val_idx]),
        "history": history,
    }
    np.savez_compressed(RESULTS / f"{stem}_outer_scores.npz",
                        y=y[val_idx].astype(np.uint8), ids=ids[val_idx].astype("U16"),
                        color_score=pred_outer_color.astype(np.float32), gray_score=pred_outer_gray.astype(np.float32))
    log(json.dumps({"outer_result": {k: v for k, v in out.items() if k != "history"}}, ensure_ascii=False))
    del model, opt, sched
    torch.cuda.empty_cache()
    return out, pred_outer_color


def quota_result(y, guard, base_rank, cand_rank, fold_ids):
    quota = max(1, round(len(y) * 900 / 16377))
    core = min(quota, round(quota * 790 / 900))
    pool = min(len(y), max(core, round(len(y) * 1400 / 16377)))
    guard_order = np.argsort(-guard, kind="stable")
    selected_core = guard_order[:core]
    pool_candidates = guard_order[core:pool]
    score = (1.0 - BLEND_ALPHA) * base_rank + BLEND_ALPHA * cand_rank
    selected_rest = pool_candidates[np.argsort(-score[pool_candidates], kind="stable")[:quota-core]]
    selected = np.r_[selected_core, selected_rest]
    return {
        "tp": int(y[selected].sum()), "quota": int(quota),
        "fold_tp": [int(y[selected[fold_ids[selected] == f]].sum()) for f in range(3)],
        "pool_swaps_vs_incumbent": int(len(np.setdiff1d(selected, guard_order[:quota]))),
    }


def main():
    H = base.H
    H.set_crop(64, 96)
    H.set_margin(0.3)
    Xg, y, ids = H.load_dataset()
    Xc, yc, idc = base.load_color_views()
    y = y.astype(np.uint8)
    ids = ids.astype(str)
    if not np.array_equal(y, yc.astype(np.uint8)) or not np.array_equal(ids, idc.astype(str)):
        raise RuntimeError("gray and pseudo-color inputs do not align")
    foldmap = json.loads((SOURCE_WORK / "folds.json").read_text(encoding="utf-8"))
    rank_data = np.load(RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz", allow_pickle=False)
    labels = rank_data["y"].astype(np.uint8)
    guard = rank_data["claude_rank"].astype(np.float64)
    incumbent = rank_data["incumbent_rank"].astype(np.float64)
    if not np.array_equal(np.concatenate([y[np.isin(ids, foldmap[f])] for f in OUTER_FOLDS]), labels):
        raise RuntimeError("outer fold order/labels differ from fixed-quota reference")

    all_results = {"no_roll": [], "roll5": []}
    all_ranks = {"no_roll": [], "roll5": []}
    fold_chunks, y_chunks = [], []
    for fold in OUTER_FOLDS:
        outer_val_mask = np.isin(ids, foldmap[fold])
        train_idx = np.flatnonzero(~outer_val_mask)
        val_idx = np.flatnonzero(outer_val_mask)
        fold_chunks.append(np.full(len(val_idx), int(fold), dtype=np.uint8))
        y_chunks.append(y[val_idx])
        for variant in ("no_roll", "roll5"):
            result, pred = fit_variant(fold, variant, Xg, Xc, y, ids, train_idx, val_idx)
            all_results[variant].append(result)
            all_ranks[variant].append(rank01(pred))

    fold_ids = np.concatenate(fold_chunks)
    y_oof = np.concatenate(y_chunks)
    if not np.array_equal(y_oof, labels):
        raise RuntimeError("OOF labels are misaligned")
    summary = {
        "method": "paired outer-group evaluation of no-roll vs +/-5 degree camera-roll augmentation; full outer-train data, fixed 12 epochs",
        "arch": base.ARCH, "seed": SEED, "roll_degrees": ROLL_DEGREES,
        "fixed_blend_alpha": BLEND_ALPHA,
        "quota_policy": "900/16377 global quota, 790 protected core, 1400 guard pool",
        "baseline_incumbent_tp": quota_result(labels, guard, incumbent, incumbent, fold_ids),
        "variants": {},
        "caveat": "one seed and three previously inspected acquisition folds; outer fold is not used for epoch, checkpoint, or blend selection; leaderboard score is unknown",
    }
    for variant in ("no_roll", "roll5"):
        candidate_rank = np.concatenate(all_ranks[variant])
        summary["variants"][variant] = {
            "outer_fixed_quota": quota_result(labels, guard, incumbent, candidate_rank, fold_ids),
            "outer_metrics_by_fold": [{k: r[k] for k in ("outer_fold", "outer_color", "outer_gray")} for r in all_results[variant]],
            "candidate_rank_only_ap_by_fold": [base.average_precision(labels[fold_ids == int(f)], candidate_rank[fold_ids == int(f)]) for f in OUTER_FOLDS],
        }
    out = RESULTS / "pv_palette_roll_fixed_oof.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS / "pv_palette_roll_fixed_oof_ranks.npz",
                        y=labels, fold_ids=fold_ids,
                        no_roll=np.concatenate(all_ranks["no_roll"]),
                        roll5=np.concatenate(all_ranks["roll5"]))
    log(json.dumps({"summary": {k: v for k, v in summary.items() if k != "variants"}, "variants": summary["variants"], "saved": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
