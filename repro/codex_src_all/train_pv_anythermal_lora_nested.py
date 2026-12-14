"""Nested group OOF for parameter-efficient AnyThermal DINOv2 LoRA fine-tuning."""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "pv_anythermal_lora_nested"
LOG = ROOT / "logs" / "pv_anythermal_lora_nested.log"
OUT_JSON = RESULTS / "pv_anythermal_lora_nested.json"
OUT_NPZ = RESULTS / "pv_anythermal_lora_nested_scores.npz"
sys.path.insert(0, str(WORK))
import hotspot_cls as H  # noqa: E402
sys.path.insert(0, str(ROOT / "src"))
from extract_anythermal_patch_tokens import INPUT_SIZE, load_anythermal_dinov2
import train_pv_palette_dg as palette

BASE_PATH = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
META_PATH = RESULTS / "pv_size_conditional_rank_oof_features.npz"
PAIR_FILES = [
    RESULTS / "pv_nested_group_pairwise_full_oof_scores.npz",
    RESULTS / "pv_nested_group_pairwise_full_oof_seed48_scores.npz",
    RESULTS / "pv_nested_group_pairwise_full_oof_seed49_scores.npz",
    RESULTS / "pv_nested_group_pairwise_ckptbce_seed51_scores.npz",
]

SEED = 20261026
POS_GROUPS_INNER = {"G01": "G03", "G02": "G03", "G03": "G02", "G04": "G03"}
RANK = 8
LORA_ALPHA = 16
HIDDEN = 128
TOP_K = 4
DROPOUT = 0.25
LORA_LR = 2e-5
HEAD_LR = 7e-4
WEIGHT_DECAY = 0.03
PAIR_BATCH = 16
EXTRA_NEGATIVES = 16
MAX_EPOCHS = 8
PATIENCE = 3
MIN_EPOCHS = 3
STEPS_PER_EPOCH = 80
PAIRWISE_WEIGHT = 0.5
CONSISTENCY_WEIGHT = 0.08
RATE = 900 / 16377
BLEND_ALPHA = 0.257
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(1, 3, 1, 1)

for p in (MODELS, LOG.parent, RESULTS):
    p.mkdir(parents=True, exist_ok=True)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank=RANK, alpha=LORA_ALPHA):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(x)) * self.scale


class AnyThermalMIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = load_anythermal_dinov2()
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        # Adapt query/key/value projections in the last two transformer blocks.
        for i in (10, 11):
            self.encoder.blocks[i].attn.qkv = LoRALinear(self.encoder.blocks[i].attn.qkv)
        self.head = nn.Sequential(
            nn.LayerNorm(768),
            nn.Linear(768, HIDDEN),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, 1),
        )

    def forward(self, image):
        tokens = self.encoder.forward_features(image)[:, 1:, :]
        patch_logits = self.head(tokens).squeeze(-1)
        return torch.topk(patch_logits, k=TOP_K, dim=1).values.mean(dim=1)


def log(obj):
    line = json.dumps(obj, ensure_ascii=False)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def group_mapping(ids):
    path = SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        image_groups = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    missing = sorted(set(ids.astype(str)) - set(image_groups))
    if missing:
        raise RuntimeError(f"missing source groups: {missing[:5]}")
    return np.asarray([image_groups[i] for i in ids.astype(str)], dtype="U8")


def average_precision(y, score):
    y = np.asarray(y, dtype=np.uint8)
    return float(average_precision_score(y, np.asarray(score, dtype=np.float64))) if y.sum() else None


def build_pair_pools(idx, y, groups, ids):
    pools = {}
    for group in sorted(np.unique(groups[idx]).tolist()):
        rows_g = idx[groups[idx] == group]
        records = []
        for image_id in np.unique(ids[rows_g]):
            rows = rows_g[ids[rows_g] == image_id]
            pos, neg = rows[y[rows] == 1], rows[y[rows] == 0]
            if len(pos) and len(neg):
                records.append((pos, neg))
        if records:
            pools[group] = records
    if not pools:
        raise RuntimeError("no positive/negative same-image pairs in train data")
    return pools


def sample_pairs(rng, pools):
    names = sorted(pools)
    slots = [PAIR_BATCH // len(names)] * len(names)
    for i in range(PAIR_BATCH - sum(slots)):
        slots[i] += 1
    pairs = []
    for group, n in zip(names, slots):
        records = pools[group]
        for _ in range(n):
            pos, neg = records[int(rng.integers(len(records)))]
            pairs.append((int(rng.choice(pos)), int(rng.choice(neg))))
    return np.asarray(pairs, dtype=np.int64)


def sample_extra_negatives(rng, train_idx, y, groups):
    pools = {g: train_idx[(groups[train_idx] == g) & (y[train_idx] == 0)]
             for g in sorted(np.unique(groups[train_idx]).tolist())}
    pools = {g: x for g, x in pools.items() if len(x)}
    names = sorted(pools)
    slots = [EXTRA_NEGATIVES // len(names)] * len(names)
    for i in range(EXTRA_NEGATIVES - sum(slots)):
        slots[i] += 1
    out = []
    for group, n in zip(names, slots):
        if n:
            out.extend(rng.choice(pools[group], size=n, replace=True).tolist())
    return np.asarray(out, dtype=np.int64)


def preprocess(X, idx, augment, rng=None):
    raw = np.asarray(X[idx, 2], dtype=np.float32).copy()
    if augment:
        for j in range(len(raw)):
            if rng.random() < 0.5:
                raw[j] = raw[j, :, ::-1]
            if rng.random() < 0.5:
                raw[j] = raw[j, ::-1, :]
            gamma = float(rng.uniform(0.8, 1.25))
            raw[j] = np.power(np.clip(raw[j], 0, 1), gamma)
            if rng.random() < 0.35:
                raw[j] = np.clip((raw[j] - 0.5) * rng.uniform(0.8, 1.2) + 0.5, 0, 1)
    xb = torch.from_numpy(raw[:, None]).repeat(1, 3, 1, 1).cuda(non_blocking=True)
    xb = F.interpolate(xb, size=INPUT_SIZE, mode="bilinear", align_corners=False)
    return (xb - MEAN) / STD


def predict(model, X, idx, batch=32):
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(idx), batch):
            rows = idx[start:start+batch]
            xb = preprocess(X, rows, False)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(xb).float()
            out.append(z.cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def pairwise_loss(z):
    pairs = z.reshape(PAIR_BATCH, 2)
    return F.softplus(pairs[:, 1] - pairs[:, 0]).mean()


def train(stage, outer_group, train_idx, y, groups, ids, Xg, Xc, epochs, val_idx=None, seed_offset=0):
    seed = SEED + seed_offset
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 19)
    model = AnyThermalMIL().cuda()
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head.")]
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": LORA_LR, "weight_decay": WEIGHT_DECAY},
        {"params": head_params, "lr": HEAD_LR, "weight_decay": WEIGHT_DECAY},
    ])
    steps = STEPS_PER_EPOCH
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[LORA_LR, HEAD_LR], total_steps=epochs * steps,
    )
    pair_pools = build_pair_pools(train_idx, y, groups, ids)
    best_ap, best_epoch, best_state, stale = -1.0, 0, None, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        bces, pairs, consistency, grad_norms = [], [], [], []
        for _ in range(steps):
            pair_idx = sample_pairs(rng, pair_pools).reshape(-1)
            extra_neg = sample_extra_negatives(rng, train_idx, y, groups)
            rows = np.r_[pair_idx, extra_neg]
            target = np.r_[y[pair_idx].astype(np.float32), np.zeros(len(extra_neg), np.float32)]
            xg = preprocess(Xg, rows, True, rng)
            xc = preprocess(Xc, rows, True, rng)
            yt = torch.from_numpy(target).cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                zg, zc = model(xg).float(), model(xc).float()
                ce = 0.5 * (F.binary_cross_entropy_with_logits(zg, yt) +
                            F.binary_cross_entropy_with_logits(zc, yt))
                pcount = len(pair_idx)
                pr = 0.5 * (pairwise_loss(zg[:pcount]) + pairwise_loss(zc[:pcount]))
                cons = F.smooth_l1_loss(torch.sigmoid(zg), torch.sigmoid(zc))
                loss = ce + PAIRWISE_WEIGHT * pr + CONSISTENCY_WEIGHT * cons
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0).detach().cpu())
            optimizer.step()
            scheduler.step()
            bces.append(float(ce.detach().cpu()))
            pairs.append(float(pr.detach().cpu()))
            consistency.append(float(cons.detach().cpu()))
            grad_norms.append(gn)
        row = {"epoch": epoch, "train_bce": float(np.mean(bces)),
               "train_pairwise": float(np.mean(pairs)),
               "view_consistency": float(np.mean(consistency)),
               "grad_norm": float(np.mean(grad_norms))}
        if val_idx is not None:
            val_score = predict(model, Xc, val_idx)
            val_ap = average_precision(y[val_idx], val_score)
            row["inner_val_ap"] = val_ap
            if val_ap is not None and val_ap > best_ap:
                best_ap, best_epoch, stale = val_ap, epoch, 0
                state = model.state_dict()
                best_state = {n: state[n].detach().cpu().clone() for n in trainable_names}
            else:
                stale += 1
        history.append(row)
        log({"stage": stage, "outer_group": outer_group, **row})
        if val_idx is not None and epoch >= MIN_EPOCHS and stale >= PATIENCE:
            break
    if val_idx is not None:
        if best_state is None:
            raise RuntimeError("no inner checkpoint selected")
        missing, unexpected = model.load_state_dict(best_state, strict=False)
        if unexpected or any(n in trainable_names for n in missing):
            raise RuntimeError(f"failed restoring best LoRA/head state: missing={missing[:3]}, unexpected={unexpected[:3]}")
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
        raise RuntimeError("CUDA is required for LoRA training")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = True
    H.set_crop(64, 96)
    H.set_margin(0)
    Xg, y, ids = H.load_dataset()
    Xc, yc, idc = palette.load_color_views()
    y, ids = y.astype(np.uint8), ids.astype(str)
    if not np.array_equal(y, yc.astype(np.uint8)) or not np.array_equal(ids, idc.astype(str)):
        raise RuntimeError("gray and pseudo-color panels are not aligned")
    groups = group_mapping(ids)
    positive_groups = [g for g in sorted(np.unique(groups).tolist()) if y[groups == g].sum()]
    if set(positive_groups) != set(POS_GROUPS_INNER):
        raise RuntimeError(f"unexpected positive groups: {positive_groups}")
    log({"stage": "data_ready", "rows": len(y), "positives": int(y.sum()),
         "groups": {g: {"n": int((groups == g).sum()), "positive": int(y[groups == g].sum())}
                    for g in sorted(np.unique(groups).tolist())},
         "trainable_parameters": "rank-8 LoRA on qkv of blocks 10-11 plus top-4 MIL head"})

    outer_scores = np.full(len(y), np.nan, dtype=np.float32)
    outer_results = []
    for outer_i, outer_group in enumerate(positive_groups):
        inner_group = POS_GROUPS_INNER[outer_group]
        outer_val = np.flatnonzero(groups == outer_group)
        outer_train = np.flatnonzero(groups != outer_group)
        inner_val = outer_train[groups[outer_train] == inner_group]
        inner_train = outer_train[groups[outer_train] != inner_group]
        if not y[inner_val].sum() or not y[inner_train].sum() or not y[outer_val].sum():
            raise RuntimeError(f"invalid nested split for {outer_group} -> {inner_group}")
        inner_model, inner = train("inner", outer_group, inner_train, y, groups, ids,
                                   Xg, Xc, MAX_EPOCHS, inner_val, 1000 + 100 * outer_i)
        best_epoch = int(inner["best_epoch"])
        del inner_model
        torch.cuda.empty_cache()
        final_model, final = train("outer_refit", outer_group, outer_train, y, groups, ids,
                                   Xg, Xc, best_epoch, None, 2000 + 100 * outer_i)
        score = predict(final_model, Xc, outer_val)
        outer_scores[outer_val] = score
        state = {n: p.detach().cpu() for n, p in final_model.named_parameters()
                 if p.requires_grad}
        torch.save(state, MODELS / f"outer_{outer_group}_epoch{best_epoch}_lora_head.pt")
        quota = max(1, round(len(outer_val) * RATE))
        order = np.argsort(-score, kind="stable")
        row = {
            "outer_group": outer_group,
            "inner_group": inner_group,
            "outer_n": int(len(outer_val)),
            "outer_positives": int(y[outer_val].sum()),
            "outer_ap": average_precision(y[outer_val], score),
            "outer_tp_at_group_quota": int(y[outer_val][order[:quota]].sum()),
            "group_quota": quota,
            "selected_epochs": best_epoch,
            "inner_validation": inner,
            "outer_train_history": final["history"],
        }
        outer_results.append(row)
        log({"stage": "outer_complete", **{k: row[k] for k in
             ("outer_group", "inner_group", "outer_n", "outer_positives", "outer_ap", "outer_tp_at_group_quota", "selected_epochs")}})
        del final_model
        torch.cuda.empty_cache()

    # Compare the exact held-out group rankings with existing broad-fold OOF.
    base = np.load(BASE_PATH, allow_pickle=False)
    fold_meta = np.load(META_PATH, allow_pickle=False)
    oof_ids = fold_meta["ids"].astype(str)
    folds = fold_meta["fold_ids"].astype(np.uint8)
    if not np.array_equal(base["y"].astype(np.uint8), fold_meta["y"].astype(np.uint8)):
        raise RuntimeError("incumbent and OOF labels mismatch")
    pair_ranks = []
    for path in PAIR_FILES:
        p = np.load(path, allow_pickle=False)
        raw = p["erm_color_oof"].astype(np.float64)
        rank = np.empty_like(raw)
        for f in (0, 1, 2):
            m = folds == f
            rank[m] = rank01(raw[m])
        pair_ranks.append(rank)
    pair_rank = np.mean(pair_ranks, axis=0)
    pair_scores = 0.743 * base["incumbent_rank"].astype(np.float64) + BLEND_ALPHA * pair_rank

    # OOF row order is fold-concatenated; resolve duplicate frame IDs by occurrence.
    def make_keys(seq):
        count = {}
        out = []
        for value in seq.astype(str):
            ix = count.get(value, 0)
            out.append((value, ix))
            count[value] = ix + 1
        return out
    feature_idx = {key: i for i, key in enumerate(make_keys(ids))}
    oof_to_feature = np.asarray([feature_idx[k] for k in make_keys(oof_ids)], dtype=np.int64)
    oof_groups = groups[oof_to_feature]
    comparisons = []
    for row in outer_results:
        group = row["outer_group"]
        val = np.flatnonzero(oof_groups == group)
        q = max(1, round(len(val) * RATE))
        baselines = {}
        for name, score in (("incumbent", base["incumbent_rank"]), ("pairwise_0257", pair_scores)):
            s = score[val]
            order = np.argsort(-s, kind="stable")
            baselines[name] = {"ap": average_precision(base["y"][val], s),
                               "tp_at_group_quota": int(base["y"][val][order[:q]].sum())}
        feat_val = np.flatnonzero(groups == group)
        s = outer_scores[feat_val]
        order = np.argsort(-s, kind="stable")
        comparisons.append({
            "group": group,
            "n": int(len(feat_val)),
            "positives": int(y[feat_val].sum()),
            "lora_mil_ap": average_precision(y[feat_val], s),
            "lora_mil_tp_at_group_quota": int(y[feat_val][order[:q]].sum()),
            "group_quota": q,
            "broad_fold_oof_baselines": baselines,
        })

    output = {
        "method": "AnyThermal DINOv2-B/14 with rank-8 LoRA adapters on QKV in blocks 10-11, frozen remaining backbone, trainable top-4 patch MIL head",
        "validation": "nested leave-one-positive-acquisition-group-out; each outer epoch selected using a separate entire positive group",
        "settings": {"rank": RANK, "alpha": LORA_ALPHA, "hidden": HIDDEN,
                     "top_k": TOP_K, "dropout": DROPOUT, "lora_lr": LORA_LR,
                     "head_lr": HEAD_LR, "weight_decay": WEIGHT_DECAY,
                     "batch_pairs": PAIR_BATCH, "extra_negatives": EXTRA_NEGATIVES,
                     "max_epochs": MAX_EPOCHS, "steps_per_epoch": STEPS_PER_EPOCH},
        "outer_groups": outer_results,
        "group_comparisons": comparisons,
        "overfit_controls": [
            "outer group never participates in optimization or checkpoint selection",
            "checkpoint selection uses a different complete acquisition group",
            "only rank-8 adapters on the final two blocks and the small pooling head are trainable",
            "all labeled negative-only source groups contribute negative examples to training",
            "each of the four positive-bearing groups is reported independently",
        ],
        "limitations": [
            "negative-only groups contribute to training rather than serving as independent false-positive holdouts",
            "per-group quota results screen domain transfer and do not establish leaderboard score gains",
            "patch MIL supervision uses panel labels without pixel-level heat masks",
        ],
    }
    OUT_JSON.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(OUT_NPZ, ids=ids, y=y, groups=groups,
                        outer_group_oof=outer_scores,
                        broad_oof_feature_rows=oof_to_feature,
                        broad_pairwise_0257=pair_scores.astype(np.float32))
    print(json.dumps({"group_comparisons": comparisons, "saved": str(OUT_JSON)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
