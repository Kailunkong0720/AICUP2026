"""Group-held-out OOF evaluation of a fixed three-epoch pairwise BCE model."""
import csv
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "pv_pairwise_bceckpt_fixed3_oof"
LOG = ROOT / "logs" / "pv_pairwise_bceckpt_fixed3_oof.log"
SUMMARY = RESULTS / "pv_pairwise_bceckpt_fixed3_oof.json"
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
FOLDS = (0, 1, 2)
EPOCHS = 3
BATCH = 64
LR = 1e-4
WD = 0.01
CONSISTENCY = 0.08
PAIRWISE_WEIGHT = 0.5
PAIR_BATCH = 32
BLEND_WEIGHT = 0.20

for folder in (RESULTS, MODELS, LOG.parent):
    folder.mkdir(parents=True, exist_ok=True)
if LOG.exists():
    LOG.unlink()

sys.path.insert(0, str(WORK))
import hotspot_cls as H
sys.path.insert(0, str(ROOT / "src"))
import train_pv_palette_dg as palette
from eval_pv_group_crossfit_stack_oof import quota_metrics, rank01


def log(item):
    line = json.dumps(item, ensure_ascii=False)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_domains(ids):
    path = SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        mapping = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    missing = sorted(set(ids.tolist()) - set(mapping))
    if missing:
        raise RuntimeError(f"missing panel source groups: {missing[:5]}")
    names = sorted(set(mapping.values()))
    lookup = {name: i for i, name in enumerate(names)}
    return np.asarray([lookup[mapping[image_id]] for image_id in ids], dtype=np.int16), names


def make_pair_pools(train_idx, y, domains, ids):
    pools = {}
    for group in sorted(np.unique(domains[train_idx]).tolist()):
        group_idx = train_idx[domains[train_idx] == group]
        records = []
        for image_id in np.unique(ids[group_idx]):
            rows = group_idx[ids[group_idx] == image_id]
            positive, negative = rows[y[rows] == 1], rows[y[rows] == 0]
            if len(positive) and len(negative):
                records.append((positive, negative))
        if records:
            pools[int(group)] = records
    if not pools:
        raise RuntimeError("training fold contains no same-image positive/negative pairs")
    return pools


def balanced_pairs(rng, pools):
    groups = sorted(pools)
    slots = [PAIR_BATCH // len(groups)] * len(groups)
    for i in range(PAIR_BATCH - sum(slots)):
        slots[i] += 1
    pairs = []
    for group, count in zip(groups, slots):
        records = pools[group]
        for _ in range(count):
            pos, neg = records[int(rng.integers(len(records)))]
            pairs.append((int(rng.choice(pos)), int(rng.choice(neg))))
    return np.asarray(pairs, dtype=np.int64)


def pairwise_loss(logits, n_panels):
    n_pairs = n_panels // 2
    gray = logits[:n_panels].reshape(n_pairs, 2)
    color = logits[n_panels:].reshape(n_pairs, 2)
    return 0.5 * (F.softplus(gray[:, 1] - gray[:, 0]).mean()
                  + F.softplus(color[:, 1] - color[:, 0]).mean())


def augment(x):
    x = palette.augment_view(x)
    if random.random() < 0.5:
        h, w = x.shape[1:]
        dx, dy = random.randint(-w // 10, w // 10), random.randint(-h // 10, h // 10)
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        x = np.stack([cv2.warpAffine(ch, matrix, (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT_101) for ch in x])
        x = x.astype(np.float32)
    return x


def infer(model, X):
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(X), 384):
            xb = torch.from_numpy(np.asarray(X[start:start + 384], dtype=np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(xb).reshape(-1).float()
            chunks.append(torch.sigmoid(z).cpu().numpy())
    return np.concatenate(chunks)


def fit_fixed(train_idx, fold, y, domains, ids, Xg, Xc):
    seed = 51 + fold * 100 + 1000
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 17)
    model = H.build_model(ARCH).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR * 0.3, weight_decay=WD)
    batches = math.ceil(len(train_idx) / BATCH)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, total_steps=EPOCHS * batches)
    pools = make_pair_pools(train_idx, y, domains, ids)
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        bce_values, pair_values, consistency_values, grad_values = [], [], [], []
        for _ in range(batches):
            pair_idx = balanced_pairs(rng, pools)
            idx = pair_idx.reshape(-1)
            X_gray = np.stack([augment(Xg[i]) for i in idx])
            X_color = np.stack([augment(Xc[i]) for i in idx])
            X_batch = torch.from_numpy(np.concatenate([X_gray, X_color])).cuda()
            y_batch = torch.from_numpy(np.tile(y[idx].astype(np.float32), 2)).cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(X_batch).reshape(-1).float()
            bce = F.binary_cross_entropy_with_logits(logits, y_batch)
            consistency = F.smooth_l1_loss(torch.sigmoid(logits[:len(idx)]),
                                           torch.sigmoid(logits[len(idx):]))
            ranking = pairwise_loss(logits, len(idx))
            loss = bce + PAIRWISE_WEIGHT * ranking + CONSISTENCY * consistency
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0).detach().cpu())
            optimizer.step()
            scheduler.step()
            bce_values.append(float(bce.detach().cpu()))
            pair_values.append(float(ranking.detach().cpu()))
            consistency_values.append(float(consistency.detach().cpu()))
            grad_values.append(grad)
        row = {
            "epoch": epoch,
            "train_bce": float(np.mean(bce_values)),
            "train_pairwise_loss": float(np.mean(pair_values)),
            "consistency_loss": float(np.mean(consistency_values)),
            "grad_norm": float(np.mean(grad_values)),
        }
        history.append(row)
        log({"stage": "outer_train", "fold": fold, **row})
    torch.save(model.state_dict(), MODELS / f"fold{fold}_epoch{EPOCHS}.pt")
    return model, history


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    H.set_crop(64, 96)
    H.set_margin(0)
    Xg, y, ids = H.load_dataset()
    Xc, yc, idc = palette.load_color_views()
    y = y.astype(np.uint8)
    ids = ids.astype(str)
    if not np.array_equal(y, yc.astype(np.uint8)) or not np.array_equal(ids, idc.astype(str)):
        raise RuntimeError("grayscale and color views are not aligned")
    domains, domain_names = load_domains(ids)
    palette.H.AUG_EXTRA = "blur,contrast,zoom,sharp"

    fold_map = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    fold_ids = np.full(len(y), 255, dtype=np.uint8)
    for fold, image_ids in fold_map.items():
        fold_ids[np.isin(ids, image_ids)] = int(fold)
    if np.any(fold_ids == 255):
        raise RuntimeError("some panels have no outer fold")

    base = np.load(RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz",
                   allow_pickle=False)
    size = np.load(RESULTS / "pv_size_conditional_rank_oof_features.npz", allow_pickle=False)
    oof_idx = np.concatenate([np.flatnonzero(fold_ids == fold) for fold in FOLDS])
    if not np.array_equal(y[oof_idx], base["y"].astype(np.uint8)):
        raise RuntimeError("base OOF labels do not align with training data")
    if not np.array_equal(ids[oof_idx], size["ids"].astype(str)):
        raise RuntimeError("base OOF image order does not align")
    global_to_cv = np.full(len(y), -1, dtype=np.int64)
    global_to_cv[oof_idx] = np.arange(len(oof_idx))
    ycv = base["y"].astype(np.uint8)
    folds_cv = size["fold_ids"].astype(np.uint8)
    incumbent = base["incumbent_rank"].astype(np.float64)
    guard = base["claude_rank"].astype(np.float64)
    raw_oof = np.full(len(ycv), np.nan, dtype=np.float64)
    outcomes = []

    for fold in FOLDS:
        train_idx = np.flatnonzero(fold_ids != fold)
        val_idx = np.flatnonzero(fold_ids == fold)
        log({"stage": "split", "fold": fold, "train_n": len(train_idx),
             "train_pos": int(y[train_idx].sum()), "outer_n": len(val_idx),
             "outer_pos": int(y[val_idx].sum())})
        model, history = fit_fixed(train_idx, fold, y, domains, ids, Xg, Xc)
        prediction = infer(model, Xc[val_idx])
        positions = global_to_cv[val_idx]
        raw_oof[positions] = prediction
        outcomes.append({"fold": fold, "outer_ap": float(palette.average_precision(y[val_idx], prediction)),
                         "epochs": history})
        log({"stage": "outer_complete", "fold": fold, "outer_ap": outcomes[-1]["outer_ap"]})
        del model
        torch.cuda.empty_cache()

    if np.isnan(raw_oof).any():
        raise RuntimeError("OOF predictions are incomplete")
    rank_oof = np.empty_like(raw_oof)
    for fold in FOLDS:
        mask = folds_cv == fold
        rank_oof[mask] = rank01(raw_oof[mask])
    blended = (1 - BLEND_WEIGHT) * incumbent + BLEND_WEIGHT * rank_oof
    result = {
        "method": "fixed three-epoch outer group OOF, same-image pairwise softplus plus BCE and paired-view consistency; no inner-checkpoint selection",
        "arch": ARCH,
        "epochs": EPOCHS,
        "pairwise_weight": PAIRWISE_WEIGHT,
        "consistency_weight": CONSISTENCY,
        "seed_by_fold": {str(f): 51 + f * 100 + 1000 for f in FOLDS},
        "domain_names": domain_names,
        "outer_results": outcomes,
        "quota_comparison": {
            "pairwise_alpha020": quota_metrics(ycv, guard, blended, folds_cv),
            "incumbent": quota_metrics(ycv, guard, incumbent, folds_cv),
        },
        "caveat": "Three held-out groups and one fixed-epoch seed per fold; compare with the existing model OOF before full-data training.",
    }
    SUMMARY.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS / "pv_pairwise_bceckpt_fixed3_oof_scores.npz",
                        y=ycv, fold_ids=folds_cv, color_oof=raw_oof,
                        rank_oof=rank_oof, blend_020_oof=blended)
    log({"stage": "complete", "quota_comparison": result["quota_comparison"]})


if __name__ == "__main__":
    main()
