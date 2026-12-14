"""Fixed-epoch group CV for a CAFormer palette-DG architecture ablation.

No outer-fold epoch selection is used. All outputs stay on D:\\codextaiyang;
C:\\AICUP_太陽面板 is read-only.
"""
import json, math, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "pv_caformer_s18_lowlr_cv"
LOG = ROOT / "logs" / "pv_caformer_s18_lowlr_cv.log"
ARCH = "timm:caformer_s18.sail_in22k_ft_in1k"
FOLDS = ("0", "1", "2", "3")
SEED = 23
EPOCHS = 12
CHECK_EPOCHS = (3, 6, 9, 12)
BATCH = 64
LR = 3e-5
CONSISTENCY = 0.08
RATE = 900 / 16377

for p in (RESULTS, MODELS, LOG.parent):
    p.mkdir(parents=True, exist_ok=True)
if LOG.exists():
    LOG.unlink()
sys.path.insert(0, str(WORK))
import hotspot_cls as H
sys.path.insert(0, str(ROOT / "src"))
import train_pv_palette_dg as palette
from eval_pv_group_crossfit_stack_oof import quota_metrics, rank01


def log(s):
    print(s, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(s + "\n")


def metric(y, score):
    y = np.asarray(y, np.uint8)
    score = np.asarray(score, np.float64)
    k = max(1, round(len(y) * RATE))
    chosen = np.argsort(-score, kind="stable")[:k]
    row = {"n": int(len(y)), "positives": int(y.sum()), "top_rate_k": int(k),
           "top_rate_tp": int(y[chosen].sum()), "top_rate_fp": int(k - y[chosen].sum())}
    if y.sum():
        m = palette.score_metrics(y, score, np.arange(len(y)).astype(str))
        row.update({"auc": m["auc"], "ap": m["ap"], "f1_best": m["f1_best"]})
    else:
        row.update({"auc": None, "ap": None, "f1_best": None})
    return row


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    H.set_crop(64, 96)
    H.set_margin(0)
    Xg, y, ids = H.load_dataset()
    Xc, yc, idc = palette.load_color_views()
    y = y.astype(np.uint8)
    ids = ids.astype(str)
    if not (np.array_equal(y, yc.astype(np.uint8)) and np.array_equal(ids, idc.astype(str))):
        raise RuntimeError("gray/pseudo-color row alignment mismatch")
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    fold_id = np.full(len(y), 255, dtype=np.uint8)
    for f in FOLDS:
        fold_id[np.isin(ids, foldmap[f])] = int(f)
    if np.any(fold_id == 255):
        raise RuntimeError("some rows are absent from folds.json")

    base_npz = np.load(RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz", allow_pickle=False)
    base_indices = np.concatenate([np.flatnonzero(np.isin(ids, foldmap[f])) for f in ("0", "1", "2")])
    if not np.array_equal(y[base_indices], base_npz["y"].astype(np.uint8)):
        raise RuntimeError("training labels do not align with existing positive-fold OOF rows")
    ref = np.load(RESULTS / "pv_size_conditional_rank_oof_features.npz", allow_pickle=False)
    if not np.array_equal(ids[base_indices], ref["ids"].astype(str)):
        raise RuntimeError("training IDs do not align with the existing OOF feature row order")

    H.AUG_EXTRA = "blur,shift,contrast,zoom,sharp"
    checkpoints = {e: np.full(len(y), np.nan, dtype=np.float32) for e in CHECK_EPOCHS}
    fold_summaries = []
    log(json.dumps({"status": "start", "arch": ARCH, "seed": SEED,
                    "dataset_shape": list(Xg.shape), "positives": int(y.sum()),
                    "fold_images": {f: len(foldmap[f]) for f in FOLDS},
                    "fold_rows": {f: int((fold_id == int(f)).sum()) for f in FOLDS},
                    "fold_positive": {f: int(y[fold_id == int(f)].sum()) for f in FOLDS},
                    "epochs": EPOCHS, "checkpoint_epochs": CHECK_EPOCHS}, ensure_ascii=False))

    for f in FOLDS:
        val = fold_id == int(f)
        train_idx = np.flatnonzero(~val)
        val_idx = np.flatnonzero(val)
        npos = int(y[train_idx].sum())
        nneg = int(len(train_idx) - npos)
        torch.manual_seed(SEED + int(f)); torch.cuda.manual_seed_all(SEED + int(f))
        random.seed(SEED + int(f)); np.random.seed(SEED + int(f))
        model = H.build_model(ARCH).to("cuda")
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR * 0.3, weight_decay=0.05)
        steps = math.ceil(len(train_idx) / BATCH)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR, total_steps=EPOCHS * steps)
        pos_w = torch.tensor([nneg / max(npos, 1) / 4.0], device="cuda")
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
        weights = np.where(y[train_idx] == 1, 8.0, 1.0).astype(np.float64)
        weights /= weights.sum()
        log(json.dumps({"status": "fold_start", "fold": f, "train_rows": len(train_idx),
                        "train_pos": npos, "valid_rows": len(val_idx), "valid_pos": int(y[val_idx].sum())}, ensure_ascii=False))
        history = []
        for epoch in range(1, EPOCHS + 1):
            model.train()
            chosen = np.random.choice(train_idx, size=len(train_idx), replace=True, p=weights)
            total = 0.0
            for start in range(0, len(chosen), BATCH):
                ix = chosen[start:start+BATCH]
                xg = np.stack([palette.augment_view(Xg[i]) for i in ix])
                xc = np.stack([palette.augment_view(Xc[i]) for i in ix])
                xb = torch.from_numpy(np.concatenate([xg, xc])).to("cuda")
                yb = torch.from_numpy(y[ix].astype(np.float32)).to("cuda")
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(xb).squeeze(1).float()
                lg, lc = logits[:len(ix)], logits[len(ix):]
                loss = 0.5 * (loss_fn(lg, yb) + loss_fn(lc, yb))
                loss = loss + CONSISTENCY * F.smooth_l1_loss(torch.sigmoid(lg), torch.sigmoid(lc))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step(); scheduler.step()
                total += float(loss.detach()) * len(ix)
            row = {"epoch": epoch, "loss": total / len(chosen)}
            if epoch in CHECK_EPOCHS:
                pred = palette.model_predict(model, Xc[val_idx])
                checkpoints[epoch][val_idx] = pred.astype(np.float32)
                row["validation"] = metric(y[val_idx], pred)
                if int(y[val_idx].sum()) == 0:
                    row["mean_score_neg_only_fold"] = float(np.mean(pred))
                    row["p99_score_neg_only_fold"] = float(np.quantile(pred, 0.99))
            history.append(row)
            log(json.dumps({"fold": f, **row}, ensure_ascii=False))
        ckpt = MODELS / f"caformer_s18_f{f}_s{SEED}_e{EPOCHS}.pt"
        torch.save(model.state_dict(), ckpt)
        fold_summaries.append({"fold": f, "checkpoint": str(ckpt), "history": history})
        del model, optimizer, scheduler
        torch.cuda.empty_cache()

    summary = {"method": "CAFormer-S18 with reduced peak LR 3e-5 and weight decay 0.05; same paired views, folds, and fixed 12-epoch schedule; no held-out fold checkpoint selection",
               "architecture": ARCH, "seed": SEED, "learning_rate": LR, "weight_decay": 0.05,
               "batch_per_view": BATCH, "positive_sampling_weight": 8.0,
               "positive_loss_weight": "neg/pos/4", "consistency_weight": CONSISTENCY,
               "outer_folds": list(FOLDS), "checkpoints_evaluated_without_selection": list(CHECK_EPOCHS),
               "folds": fold_summaries, "checkpoints": {}}
    baseline = base_npz["incumbent_rank"].astype(np.float64)
    guard = base_npz["claude_rank"].astype(np.float64)
    ycv = base_npz["y"].astype(np.uint8)
    foldcv = ref["fold_ids"].astype(np.uint8)
    for ep, scores in checkpoints.items():
        if not np.isfinite(scores).all():
            raise RuntimeError(f"missing predictions for epoch {ep}")
        ep_scores = scores[base_indices]
        candidate_rank = np.empty(len(base_indices), dtype=np.float64)
        for f in (0, 1, 2):
            m = foldcv == f
            candidate_rank[m] = rank01(ep_scores[m])
        rows = {}
        rows["candidate_only"] = quota_metrics(ycv, guard, candidate_rank, foldcv)
        for alpha in (0.05, 0.10, 0.20, 0.30):
            rows[f"blend_{alpha:.2f}"] = quota_metrics(ycv, guard, (1-alpha)*baseline + alpha*candidate_rank, foldcv)
        rows["fold_metrics"] = {str(f): metric(y[fold_id == f], scores[fold_id == f]) for f in (0,1,2,3)}
        summary["checkpoints"][str(ep)] = rows
        log(json.dumps({"status": "fixed_quota_summary", "epoch": ep, "results": rows}, ensure_ascii=False))

    np.savez_compressed(RESULTS / "pv_caformer_s18_lowlr_oof_scores.npz",
                        y=y.astype(np.uint8), ids=ids.astype("U16"), fold_ids=fold_id,
                        **{f"epoch_{ep}": scores for ep, scores in checkpoints.items()})
    out = RESULTS / "pv_caformer_s18_lowlr_oof.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(json.dumps({"status": "complete", "summary": str(out), "scores": str(RESULTS / 'pv_caformer_s18_lowlr_oof_scores.npz')}, ensure_ascii=False))


if __name__ == "__main__":
    main()
