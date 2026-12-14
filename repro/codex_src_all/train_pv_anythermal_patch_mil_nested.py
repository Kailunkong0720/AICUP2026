"""Nested exact-group OOF for a frozen AnyThermal DINOv2 patch-level MIL head."""
from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "pv_anythermal_patch_mil_nested"
LOG = ROOT / "logs" / "pv_anythermal_patch_mil_nested.log"
FEATURE_META = CACHE / "anythermal_pv_patch_tokens_v1.json"
GRAY_PATH = CACHE / "anythermal_pv_patch_tokens_gray_v1.npy"
COLOR_PATH = CACHE / "anythermal_pv_patch_tokens_color_v1.npy"
BASE_PATH = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
META_PATH = RESULTS / "pv_size_conditional_rank_oof_features.npz"
PAIR_FILES = [
    RESULTS / "pv_nested_group_pairwise_full_oof_scores.npz",
    RESULTS / "pv_nested_group_pairwise_full_oof_seed48_scores.npz",
    RESULTS / "pv_nested_group_pairwise_full_oof_seed49_scores.npz",
    RESULTS / "pv_nested_group_pairwise_ckptbce_seed51_scores.npz",
]
OUT_JSON = RESULTS / "pv_anythermal_patch_mil_nested.json"
OUT_NPZ = RESULTS / "pv_anythermal_patch_mil_nested_scores.npz"

SEED = 20261025
HIDDEN = 192
TOP_K = 4
DROPOUT = 0.30
LR = 8e-4
WEIGHT_DECAY = 0.02
PAIRWISE_WEIGHT = 0.50
CONSISTENCY_WEIGHT = 0.08
PAIR_BATCH = 32
MAX_EPOCHS = 18
PATIENCE = 4
MIN_EPOCHS = 4
RATE = 900 / 16377
BLEND_ALPHA = 0.257
POS_GROUPS_INNER = {"G01": "G03", "G02": "G03", "G03": "G02", "G04": "G03"}

for p in (MODELS, LOG.parent, RESULTS):
    p.mkdir(parents=True, exist_ok=True)


class PatchMIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(768)
        self.scorer = nn.Sequential(
            nn.Linear(768, HIDDEN),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, 1),
        )

    def forward(self, tokens):
        patch_logits = self.scorer(self.norm(tokens)).squeeze(-1)
        return torch.topk(patch_logits, k=TOP_K, dim=1).values.mean(dim=1)


def log(obj):
    line = json.dumps(obj, ensure_ascii=False)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def occurrence_keys(ids):
    counts = {}
    keys = []
    for value in ids.astype(str):
        occurrence = counts.get(value, 0)
        keys.append((value, occurrence))
        counts[value] = occurrence + 1
    return keys


def group_mapping(ids):
    path = SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        image_groups = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    missing = sorted(set(ids.astype(str)) - set(image_groups))
    if missing:
        raise RuntimeError(f"missing source groups for IDs: {missing[:5]}")
    return np.asarray([image_groups[i] for i in ids.astype(str)], dtype="U8")


def average_precision(y, score):
    y = np.asarray(y, dtype=np.uint8)
    if not y.sum():
        return None
    return float(average_precision_score(y, np.asarray(score, dtype=np.float64)))


def build_pair_pools(idx, y, groups, ids):
    pools = {}
    for group in sorted(np.unique(groups[idx]).tolist()):
        group_rows = idx[groups[idx] == group]
        records = []
        for image_id in np.unique(ids[group_rows]):
            rows = group_rows[ids[group_rows] == image_id]
            pos, neg = rows[y[rows] == 1], rows[y[rows] == 0]
            if len(pos) and len(neg):
                records.append((pos, neg))
        if records:
            pools[group] = records
    if not pools:
        raise RuntimeError("no same-image positive/negative pairs in training split")
    return pools


def sample_pairs(rng, pools):
    group_names = sorted(pools)
    per_group = [PAIR_BATCH // len(group_names)] * len(group_names)
    for i in range(PAIR_BATCH - sum(per_group)):
        per_group[i] += 1
    pairs = []
    for group, count in zip(group_names, per_group):
        records = pools[group]
        for _ in range(count):
            pos, neg = records[int(rng.integers(len(records)))]
            pairs.append((int(rng.choice(pos)), int(rng.choice(neg))))
    return np.asarray(pairs, dtype=np.int64)


def sample_extra_negatives(rng, idx, y, groups, count=PAIR_BATCH):
    pools = {g: idx[(groups[idx] == g) & (y[idx] == 0)] for g in sorted(np.unique(groups[idx]).tolist())}
    pools = {g: rows for g, rows in pools.items() if len(rows)}
    names = sorted(pools)
    per_group = [count // len(names)] * len(names)
    for i in range(count - sum(per_group)):
        per_group[i] += 1
    samples = []
    for group, n in zip(names, per_group):
        if n:
            samples.extend(rng.choice(pools[group], size=n, replace=True).tolist())
    return np.asarray(samples, dtype=np.int64)


def pairwise_loss(logits):
    pairs = logits.reshape(PAIR_BATCH, 2)
    return F.softplus(pairs[:, 1] - pairs[:, 0]).mean()


def predict(model, features, idx, batch=64):
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(idx), batch):
            rows = idx[start:start+batch]
            xb = torch.from_numpy(np.asarray(features[rows], dtype=np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(xb).float()
            out.append(z.cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def fit_head(stage, outer_group, train_idx, y, groups, ids, gray, color, epochs,
             val_idx=None, seed_offset=0):
    seed = SEED + seed_offset
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed + 17)
    model = PatchMIL().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    batches = max(1, math.ceil(len(train_idx) / (PAIR_BATCH * 3)))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR,
                                                   total_steps=epochs * batches)
    pools = build_pair_pools(train_idx, y, groups, ids)
    best_ap = -1.0
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        bce_values, pair_values, consistency_values, grad_values = [], [], [], []
        for _ in range(batches):
            pairs = sample_pairs(rng, pools)
            pair_idx = pairs.reshape(-1)
            extra_neg = sample_extra_negatives(rng, train_idx, y, groups)
            idx = np.r_[pair_idx, extra_neg]
            target = np.r_[y[pair_idx].astype(np.float32), np.zeros(len(extra_neg), np.float32)]
            xg = torch.from_numpy(np.asarray(gray[idx], dtype=np.float32)).cuda()
            xc = torch.from_numpy(np.asarray(color[idx], dtype=np.float32)).cuda()
            yt = torch.from_numpy(target).cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                zg = model(xg).float()
                zc = model(xc).float()
                ce = 0.5 * (F.binary_cross_entropy_with_logits(zg, yt) +
                            F.binary_cross_entropy_with_logits(zc, yt))
                pcount = len(pair_idx)
                pr = 0.5 * (pairwise_loss(zg[:pcount]) + pairwise_loss(zc[:pcount]))
                cons = F.smooth_l1_loss(torch.sigmoid(zg), torch.sigmoid(zc))
                loss = ce + PAIRWISE_WEIGHT * pr + CONSISTENCY_WEIGHT * cons
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0).detach().cpu())
            optimizer.step()
            scheduler.step()
            bce_values.append(float(ce.detach().cpu()))
            pair_values.append(float(pr.detach().cpu()))
            consistency_values.append(float(cons.detach().cpu()))
            grad_values.append(grad)

        row = {"epoch": epoch, "train_bce": float(np.mean(bce_values)),
               "train_pairwise": float(np.mean(pair_values)),
               "view_consistency": float(np.mean(consistency_values)),
               "grad_norm": float(np.mean(grad_values))}
        if val_idx is not None:
            val_score = predict(model, color, val_idx)
            val_ap = average_precision(y[val_idx], val_score)
            row["inner_val_ap"] = val_ap
            if val_ap is not None and val_ap > best_ap:
                best_ap = val_ap
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
        history.append(row)
        log({"stage": stage, "outer_group": outer_group, **row})
        if val_idx is not None and epoch >= MIN_EPOCHS and stale >= PATIENCE:
            break

    if val_idx is not None:
        if best_state is None:
            raise RuntimeError("inner split failed to select a checkpoint")
        torch.save(best_state, MODELS / f"inner_outer_{outer_group}_epoch{best_epoch}.pt")
        model.load_state_dict(best_state)
        result = {"best_epoch": best_epoch, "best_inner_ap": best_ap, "history": history}
    else:
        result = {"final_epoch": epochs, "history": history}
    return model, result


def rank01(x):
    from scipy.stats import rankdata
    x = np.asarray(x, dtype=np.float64)
    return (rankdata(x, method="average") - 1) / max(len(x) - 1, 1)


def main():
    if LOG.exists():
        LOG.unlink()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for MIL head training")
    torch.set_num_threads(8)
    meta = json.loads(FEATURE_META.read_text(encoding="utf-8"))
    ids = np.asarray(meta["ids"], dtype="U16")
    y = np.asarray(meta["labels"], dtype=np.uint8)
    groups = group_mapping(ids)
    gray = np.load(GRAY_PATH, mmap_mode="r", allow_pickle=False)
    color = np.load(COLOR_PATH, mmap_mode="r", allow_pickle=False)
    expected_shape = (len(ids), 176, 768)
    if gray.shape != expected_shape or color.shape != expected_shape:
        raise RuntimeError(f"patch token cache shape mismatch: {gray.shape}, {color.shape}")
    positive_groups = [g for g in sorted(np.unique(groups).tolist()) if y[groups == g].sum()]
    if set(positive_groups) != set(POS_GROUPS_INNER):
        raise RuntimeError(f"positive acquisition groups changed: {positive_groups}")
    log({"stage": "data_ready", "rows": len(y), "positives": int(y.sum()),
         "groups": {g: {"n": int((groups == g).sum()), "positive": int(y[groups == g].sum())}
                    for g in sorted(np.unique(groups).tolist())},
         "feature_shape": list(expected_shape)})

    outer_scores = np.full(len(y), np.nan, dtype=np.float32)
    outer_results = []
    for outer_i, outer_group in enumerate(positive_groups):
        inner_group = POS_GROUPS_INNER[outer_group]
        val_outer = np.flatnonzero(groups == outer_group)
        outer_train = np.flatnonzero(groups != outer_group)
        inner_val = outer_train[groups[outer_train] == inner_group]
        inner_train = outer_train[groups[outer_train] != inner_group]
        if not y[inner_val].sum() or not y[inner_train].sum() or not y[val_outer].sum():
            raise RuntimeError(f"invalid nested split for {outer_group} -> {inner_group}")
        inner_model, inner = fit_head(
            "inner", outer_group, inner_train, y, groups, ids, gray, color,
            MAX_EPOCHS, inner_val, seed_offset=1000 + outer_i * 100,
        )
        best_epoch = int(inner["best_epoch"])
        del inner_model
        torch.cuda.empty_cache()
        final_model, final = fit_head(
            "outer_refit", outer_group, outer_train, y, groups, ids, gray, color,
            best_epoch, None, seed_offset=2000 + outer_i * 100,
        )
        score = predict(final_model, color, val_outer)
        outer_scores[val_outer] = score
        torch.save(final_model.state_dict(), MODELS / f"patch_mil_outer_{outer_group}_epoch{best_epoch}.pt")
        outer_quota = max(1, round(len(val_outer) * RATE))
        outer_order = np.argsort(-score, kind="stable")
        outer_results.append({
            "outer_group": outer_group,
            "inner_group": inner_group,
            "outer_n": int(len(val_outer)),
            "outer_positives": int(y[val_outer].sum()),
            "outer_ap": average_precision(y[val_outer], score),
            "outer_tp_at_group_quota": int(y[val_outer][outer_order[:outer_quota]].sum()),
            "group_quota": outer_quota,
            "selected_epochs": best_epoch,
            "inner_validation": inner,
            "outer_training_history": final["history"],
        })
        log({"stage": "outer_complete", **{k: outer_results[-1][k] for k in
             ("outer_group", "inner_group", "outer_n", "outer_positives", "outer_ap", "outer_tp_at_group_quota", "selected_epochs")}})
        del final_model
        torch.cuda.empty_cache()

    # Fair per-group comparisons against group-excluded incumbent OOF scores.
    base = np.load(BASE_PATH, allow_pickle=False)
    fold_meta = np.load(META_PATH, allow_pickle=False)
    oof_ids = fold_meta["ids"].astype(str)
    folds = fold_meta["fold_ids"].astype(np.uint8)
    if not np.array_equal(base["y"].astype(np.uint8), fold_meta["y"].astype(np.uint8)):
        raise RuntimeError("incumbent and fold OOF labels mismatch")
    feat_lookup = {key: i for i, key in enumerate(occurrence_keys(ids))}
    oof_lookup = occurrence_keys(oof_ids)
    feature_oof_rows = np.asarray([feat_lookup[k] for k in oof_lookup], dtype=np.int64)
    if not np.array_equal(y[feature_oof_rows], base["y"].astype(np.uint8)):
        raise RuntimeError("panel token features do not align to baseline OOF rows")
    pair_ranks = []
    for path in PAIR_FILES:
        p = np.load(path, allow_pickle=False)
        if not np.array_equal(p["y"].astype(np.uint8), base["y"].astype(np.uint8)):
            raise RuntimeError(f"pairwise labels mismatch in {path.name}")
        raw = p["erm_color_oof"].astype(np.float64)
        rank = np.empty_like(raw)
        for f in (0, 1, 2):
            m = folds == f
            rank[m] = rank01(raw[m])
        pair_ranks.append(rank)
    pair_rank = np.mean(pair_ranks, axis=0)
    baseline_pair = 0.743 * base["incumbent_rank"] + 0.257 * pair_rank

    comparisons = []
    for row in outer_results:
        g = row["outer_group"]
        feat_idx = np.flatnonzero(groups == g)
        oof_mask = groups[feature_oof_rows] == g
        group_y = y[feat_idx]
        quota = max(1, round(len(feat_idx) * RATE))
        oof_rows = np.flatnonzero(oof_mask)
        base_result = {}
        for name, scores in (("incumbent", base["incumbent_rank"]), ("pairwise_0257", baseline_pair)):
            s = scores[oof_rows]
            order = np.argsort(-s, kind="stable")
            base_result[name] = {
                "ap": average_precision(base["y"][oof_rows], s),
                "tp_at_group_quota": int(base["y"][oof_rows][order[:quota]].sum()),
            }
        pred = outer_scores[feat_idx]
        order = np.argsort(-pred, kind="stable")
        comparisons.append({
            "group": g,
            "n": int(len(feat_idx)),
            "positive": int(group_y.sum()),
            "head_ap": average_precision(group_y, pred),
            "head_tp_at_group_quota": int(group_y[order[:quota]].sum()),
            "group_quota": quota,
            "baseline_group_oof": base_result,
        })

    output = {
        "method": "frozen AnyThermal DINOv2-B/14 spatial patch tokens + trainable LayerNorm/MLP top-4 multiple-instance pooling head; group-balanced same-image pairwise BCE and cross-view consistency",
        "validation": "nested leave-one-positive-acquisition-group-out across G01/G02/G03/G04; each outer epoch selected on a separate held-out positive group; all rows of outer group excluded from fit",
        "architecture": {"backbone_frozen": True, "hidden": HIDDEN, "dropout": DROPOUT,
                         "top_patch_k": TOP_K, "lr": LR, "weight_decay": WEIGHT_DECAY,
                         "pairwise_weight": PAIRWISE_WEIGHT, "consistency_weight": CONSISTENCY_WEIGHT,
                         "max_epochs": MAX_EPOCHS, "patience": PATIENCE},
        "outer_groups": outer_results,
        "group_comparisons": comparisons,
        "overfit_controls": [
            "no outer acquisition group appears in fitting or early stopping",
            "inner early stopping uses a different entire acquisition group",
            "backbone remains frozen; only a small dropout-regularized pooling head is trained",
            "negative panels are sampled across every available source group",
            "reports all four positive-bearing groups separately instead of selecting one best split",
        ],
        "limitations": [
            "negative-only groups are used as training negatives in this pilot, so their false-positive tails are not an independent holdout",
            "per-group quota and AP comparisons screen transfer, but do not guarantee an official score gain",
            "the attention head has no pixel-level hotspot masks; it learns only panel labels",
        ],
    }
    OUT_JSON.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(OUT_NPZ, ids=ids, y=y, groups=groups,
                        patch_mil_outer_oof=outer_scores,
                        baseline_oof_rows=feature_oof_rows,
                        baseline_pairwise_0257=baseline_pair.astype(np.float32))
    print(json.dumps({"group_comparisons": comparisons, "saved": str(OUT_JSON)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
