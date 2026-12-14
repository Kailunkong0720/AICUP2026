"""Nested group OOF probe for a frozen ConvNeXt multi-scale local MIL head.

The image/panel label is bag-level, so the head combines a global panel logit
with a sparse, multi-scale local evidence map. The backbone stays frozen to
limit capacity. Epoch selection uses only an inner acquisition group; each
outer group is scored once after refitting for that epoch count.
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
GROUP_CSV = SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv"
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "pv_nested_group_local_mil"
LOG = ROOT / "logs" / "pv_nested_group_local_mil.log"
OUT_JSON = RESULTS / "pv_nested_group_local_mil.json"
OUT_NPZ = RESULTS / "pv_nested_group_local_mil_scores.npz"

ARCH = "convnext_tiny.fb_in22k_ft_in1k"
SEED = 26027
FOLDS = (0, 1, 2)
INNER_FOLD = {0: 2, 1: 2, 2: 1}
MAX_EPOCHS = 14
MIN_EPOCHS = 4
PATIENCE = 3
PAIR_BATCH = 32
LR = 7e-4
WEIGHT_DECAY = 0.02
CONSISTENCY_WEIGHT = 0.08
PAIRWISE_WEIGHT = 0.50
LOCAL_TEMPERATURE = 0.7
LOCAL_WIDTH = 32
LOCAL_BLEND_INIT = -1.0
BLEND_ALPHA = 0.05
RATE = 900 / 16377

for path in (RESULTS, MODELS, LOG.parent):
    path.mkdir(parents=True, exist_ok=True)
if LOG.exists():
    LOG.unlink()

sys.path.insert(0, str(WORK))
import hotspot_cls as H  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
import train_pv_palette_dg as palette  # noqa: E402
from eval_pv_group_crossfit_stack_oof import quota_metrics, rank01  # noqa: E402


def log(obj):
    line = json.dumps(obj, ensure_ascii=False)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


class FrozenLocalMIL(nn.Module):
    """Small multiscale head over frozen ConvNeXt feature maps."""

    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model(
            ARCH, pretrained=True, features_only=True, out_indices=(1, 2, 3)
        )
        channels = self.encoder.feature_info.channels()
        self.projectors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c, LOCAL_WIDTH, kernel_size=1, bias=False),
                    nn.GroupNorm(8, LOCAL_WIDTH),
                    nn.GELU(),
                    nn.Dropout2d(0.10),
                    nn.Conv2d(LOCAL_WIDTH, 1, kernel_size=1),
                )
                for c in channels
            ]
        )
        self.global_head = nn.Sequential(
            nn.LayerNorm(sum(channels)),
            nn.Linear(sum(channels), 96),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(96, 1),
        )
        self.scale_logits = nn.Parameter(torch.zeros(len(channels)))
        self.local_blend = nn.Parameter(torch.tensor(LOCAL_BLEND_INIT))
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        # The representation is frozen; keep its normalization layers fixed.
        self.encoder.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            features = self.encoder(x)
        target_hw = features[0].shape[-2:]
        local_maps = []
        pooled = []
        for feature, projector in zip(features, self.projectors):
            score_map = projector(feature)
            if score_map.shape[-2:] != target_hw:
                score_map = F.interpolate(
                    score_map, size=target_hw, mode="bilinear", align_corners=False
                )
            local_maps.append(score_map.flatten(1))
            pooled.append(F.adaptive_avg_pool2d(feature, 1).flatten(1))
        scale = torch.softmax(self.scale_logits, dim=0)
        score_grid = sum(w * m for w, m in zip(scale, local_maps))
        # Smooth top-evidence pooling; the normalized log-sum-exp prevents the
        # number of spatial cells from changing the logit scale by itself.
        local_logit = LOCAL_TEMPERATURE * (
            torch.logsumexp(score_grid / LOCAL_TEMPERATURE, dim=1)
            - math.log(score_grid.shape[1])
        )
        global_logit = self.global_head(torch.cat(pooled, dim=1)).squeeze(1)
        return global_logit + F.softplus(self.local_blend) * local_logit


def group_ids_for_images(ids):
    with GROUP_CSV.open("r", encoding="utf-8-sig", newline="") as stream:
        mapping = {row["frame_id"]: row["group"] for row in csv.DictReader(stream)}
    missing = sorted(set(ids.astype(str)) - set(mapping))
    if missing:
        raise RuntimeError(f"missing source groups: {missing[:5]}")
    names = sorted(set(mapping.values()))
    lookup = {name: i for i, name in enumerate(names)}
    return np.asarray([lookup[mapping[str(i)]] for i in ids], np.int16), names


def pair_pools(idx, y, groups, ids):
    pools = {}
    for group in sorted(np.unique(groups[idx]).tolist()):
        rows = idx[groups[idx] == group]
        records = []
        for image_id in np.unique(ids[rows]):
            image_rows = rows[ids[rows] == image_id]
            pos, neg = image_rows[y[image_rows] == 1], image_rows[y[image_rows] == 0]
            if len(pos) and len(neg):
                records.append((pos, neg))
        if records:
            pools[int(group)] = records
    if not pools:
        raise RuntimeError("training split has no same-image positive/negative pairs")
    return pools


def sample_pairs(rng, pools):
    groups = sorted(pools)
    slots = [PAIR_BATCH // len(groups)] * len(groups)
    for i in range(PAIR_BATCH - sum(slots)):
        slots[i] += 1
    pairs = []
    for group, count in zip(groups, slots):
        records = pools[group]
        for _ in range(count):
            positive, negative = records[int(rng.integers(len(records)))]
            pairs.append((int(rng.choice(positive)), int(rng.choice(negative))))
    return np.asarray(pairs, dtype=np.int64)


def augment(x):
    x = palette.augment_view(x)
    if random.random() < 0.5:
        height, width = x.shape[1:]
        dx = random.randint(-width // 10, width // 10)
        dy = random.randint(-height // 10, height // 10)
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        x = np.stack(
            [
                cv2.warpAffine(
                    channel,
                    matrix,
                    (width, height),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                for channel in x
            ]
        ).astype(np.float32)
    return x


def infer(model, X):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(X), 256):
            batch = torch.from_numpy(np.asarray(X[start : start + 256], np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(batch).float()
            predictions.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(predictions)


def metrics(y, prediction):
    y = np.asarray(y, np.uint8)
    p = np.clip(np.asarray(prediction, np.float64), 1e-7, 1 - 1e-7)
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "ap": float(palette.average_precision(y, prediction)) if y.sum() else None,
        "bce": float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p)))),
    }


def fit(fold, stage, train_idx, y, groups, ids, Xg, Xc, epochs, val_idx=None):
    seed = SEED + int(fold) * 100 + (0 if stage == "inner" else 1000)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    model = FrozenLocalMIL().cuda()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR * 0.3, weight_decay=WEIGHT_DECAY)
    batches = max(1, math.ceil(len(train_idx) / 128))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, total_steps=epochs * batches
    )
    rng = np.random.default_rng(seed + 17)
    pools = pair_pools(train_idx, y, groups, ids)
    best_ap = -1.0
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    log({
        "stage": "fit_start",
        "fold": fold,
        "phase": stage,
        "rows": int(len(train_idx)),
        "positives": int(y[train_idx].sum()),
        "groups": sorted(np.unique(groups[train_idx]).tolist()),
        "trainable_parameters": int(sum(p.numel() for p in trainable)),
        "batches_per_epoch": int(batches),
        "max_epochs": int(epochs),
    })
    for epoch in range(1, epochs + 1):
        model.train()
        bce_values, pair_values, consistency_values = [], [], []
        for _ in range(batches):
            pair_idx = sample_pairs(rng, pools)
            rows = pair_idx.reshape(-1)
            gray = np.stack([augment(Xg[i]) for i in rows])
            color = np.stack([augment(Xc[i]) for i in rows])
            batch = torch.from_numpy(np.concatenate([gray, color])).cuda()
            target = torch.from_numpy(np.tile(y[rows].astype(np.float32), 2)).cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(batch).float()
                bce = F.binary_cross_entropy_with_logits(logits, target)
                pair_logits = logits[: len(rows)].reshape(PAIR_BATCH, 2)
                pair_loss = F.softplus(pair_logits[:, 1] - pair_logits[:, 0]).mean()
                consistency = F.smooth_l1_loss(
                    torch.sigmoid(logits[: len(rows)]),
                    torch.sigmoid(logits[len(rows) :]),
                )
                loss = bce + PAIRWISE_WEIGHT * pair_loss + CONSISTENCY_WEIGHT * consistency
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            optimizer.step()
            scheduler.step()
            bce_values.append(float(bce.detach().cpu()))
            pair_values.append(float(pair_loss.detach().cpu()))
            consistency_values.append(float(consistency.detach().cpu()))
        row = {
            "epoch": epoch,
            "train_bce_sampled": float(np.mean(bce_values)),
            "train_pairwise": float(np.mean(pair_values)),
            "train_consistency": float(np.mean(consistency_values)),
            "grad_norm": float(grad_norm.detach().cpu()),
        }
        if val_idx is not None:
            prediction = infer(model, Xc[val_idx])
            validation = metrics(y[val_idx], prediction)
            row["inner_validation"] = validation
            if validation["ap"] is not None and validation["ap"] > best_ap:
                best_ap = validation["ap"]
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
        history.append(row)
        log({"stage": "epoch", "fold": fold, "phase": stage, **row})
        if val_idx is not None and epoch >= MIN_EPOCHS and stale >= PATIENCE:
            log({"stage": "early_stop", "fold": fold, "best_epoch": best_epoch, "epoch": epoch, "best_inner_ap": best_ap})
            break
    if val_idx is not None:
        if best_state is None:
            raise RuntimeError("no inner checkpoint selected")
        model.load_state_dict(best_state)
        torch.save(best_state, MODELS / f"fold{fold}_inner_best.pt")
        return model, {"best_epoch": best_epoch, "best_inner_ap": float(best_ap), "history": history}
    torch.save(model.state_dict(), MODELS / f"fold{fold}_outer_epoch{epochs}.pt")
    return model, {"final_epoch": epochs, "history": history}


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
    if not np.array_equal(y, yc.astype(np.uint8)) or not np.array_equal(ids, idc.astype(str)):
        raise RuntimeError("gray/color row alignment mismatch")
    groups, group_names = group_ids_for_images(ids)
    palette.H.AUG_EXTRA = "blur,contrast,zoom,sharp"
    fold_map = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    fold_ids = np.full(len(y), 255, np.uint8)
    for fold, image_ids in fold_map.items():
        fold_ids[np.isin(ids, image_ids)] = int(fold)
    if np.any(fold_ids == 255):
        raise RuntimeError("unassigned source-group fold rows")

    reference = np.load(RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz", allow_pickle=False)
    meta = np.load(RESULTS / "pv_size_conditional_rank_oof_features.npz", allow_pickle=False)
    base_idx = np.concatenate([np.flatnonzero(np.isin(ids, fold_map[str(f)])) for f in FOLDS])
    if not np.array_equal(y[base_idx], reference["y"].astype(np.uint8)):
        raise RuntimeError("OOF labels do not match fixed-quota reference")
    if not np.array_equal(ids[base_idx], meta["ids"].astype(str)):
        raise RuntimeError("OOF row order does not match fixed-quota reference")
    row_to_oof = {int(row): j for j, row in enumerate(base_idx)}
    y_oof = reference["y"].astype(np.uint8)
    fold_oof = meta["fold_ids"].astype(np.uint8)
    guard = reference["claude_rank"].astype(np.float64)
    incumbent = reference["incumbent_rank"].astype(np.float64)
    local_raw = np.full(len(base_idx), np.nan, np.float32)
    fold_results = []

    log({
        "stage": "start",
        "method": "frozen ConvNeXt-Tiny multi-scale local MIL + global panel head",
        "architecture": ARCH,
        "seed": SEED,
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "group_names": group_names,
        "folds": list(FOLDS),
        "inner_fold_by_outer_fold": {str(k): v for k, v in INNER_FOLD.items()},
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "fixed_blend_alpha": BLEND_ALPHA,
    })

    for fold in FOLDS:
        outer_train = np.flatnonzero(fold_ids != fold)
        outer_val = np.flatnonzero(fold_ids == fold)
        inner_fold = INNER_FOLD[fold]
        inner_val = outer_train[fold_ids[outer_train] == inner_fold]
        inner_train = np.setdiff1d(outer_train, inner_val, assume_unique=True)
        if not len(inner_val) or not y[inner_val].sum() or not y[inner_train].sum():
            raise RuntimeError(f"invalid nested split outer={fold} inner={inner_fold}")
        log({
            "stage": "split",
            "outer_fold": fold,
            "inner_fold": inner_fold,
            "inner_train_n": int(len(inner_train)),
            "inner_train_positive": int(y[inner_train].sum()),
            "inner_val_n": int(len(inner_val)),
            "inner_val_positive": int(y[inner_val].sum()),
            "outer_n": int(len(outer_val)),
            "outer_positive": int(y[outer_val].sum()),
        })
        model, selection = fit(
            fold, "inner", inner_train, y, groups, ids, Xg, Xc, MAX_EPOCHS, inner_val
        )
        selected_epoch = selection["best_epoch"]
        del model
        torch.cuda.empty_cache()
        final_model, final = fit(
            fold, "outer", outer_train, y, groups, ids, Xg, Xc, selected_epoch, None
        )
        prediction = infer(final_model, Xc[outer_val])
        oof_rows = np.asarray([row_to_oof[int(row)] for row in outer_val])
        local_raw[oof_rows] = prediction
        outcome = {
            "outer_fold": fold,
            "inner_fold": inner_fold,
            "selected_epoch": selected_epoch,
            "best_inner_ap": selection["best_inner_ap"],
            "inner_history": selection["history"],
            "outer_validation": metrics(y[outer_val], prediction),
            "outer_score_p95_negative": float(np.quantile(prediction[y[outer_val] == 0], 0.95)),
            "outer_score_p99_negative": float(np.quantile(prediction[y[outer_val] == 0], 0.99)),
            "outer_score_max_negative": float(np.max(prediction[y[outer_val] == 0])),
            "refit_history": final["history"],
        }
        fold_results.append(outcome)
        log({
            "stage": "outer_complete",
            "outer_fold": fold,
            "selected_epoch": selected_epoch,
            "inner_best_ap": selection["best_inner_ap"],
            "outer_validation": outcome["outer_validation"],
            "outer_score_p99_negative": outcome["outer_score_p99_negative"],
            "outer_score_max_negative": outcome["outer_score_max_negative"],
        })
        del final_model
        torch.cuda.empty_cache()

    if np.isnan(local_raw).any():
        raise RuntimeError("local MIL OOF is incomplete")
    local_rank = np.empty_like(local_raw, dtype=np.float64)
    for fold in FOLDS:
        mask = fold_oof == fold
        local_rank[mask] = rank01(local_raw[mask])
    blend = (1.0 - BLEND_ALPHA) * incumbent + BLEND_ALPHA * local_rank
    baseline_metrics = quota_metrics(y_oof, guard, incumbent, fold_oof)
    candidate_metrics = quota_metrics(y_oof, guard, blend, fold_oof)
    per_fold = []
    for fold in FOLDS:
        mask = fold_oof == fold
        per_fold.append({
            "fold": int(fold),
            "baseline_ap": float(palette.average_precision(y_oof[mask], incumbent[mask])),
            "local_mil_ap": float(palette.average_precision(y_oof[mask], local_rank[mask])),
            "baseline_tp": baseline_metrics["fold_tp"][list(FOLDS).index(fold)],
            "blend_tp": candidate_metrics["fold_tp"][list(FOLDS).index(fold)],
        })
    result = {
        "method": "frozen ConvNeXt-Tiny multi-scale local MIL plus global panel head; nested acquisition-group early stopping; fixed 5% rank blend",
        "architecture": ARCH,
        "seed": SEED,
        "folds": fold_results,
        "per_fold_oof_comparison": per_fold,
        "baseline_fixed_quota": baseline_metrics,
        "candidate_fixed_quota": candidate_metrics,
        "caveats": [
            "OOF covers the three positive-bearing folds, not the four negative-only source groups.",
            "The global quota result is an exploratory partial-data proxy, not a leaderboard score.",
            "Epoch choice uses only a separate inner acquisition group; each outer fold is scored once.",
            "The image backbone is frozen; only the low-capacity multi-scale MIL head is trained.",
        ],
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(
        OUT_NPZ,
        y=y_oof,
        fold_ids=fold_oof,
        local_mil_raw_oof=local_raw,
        local_mil_rank_oof=local_rank,
        incumbent_rank=incumbent,
        fixed_blend_rank=blend,
    )
    log({"stage": "complete", "baseline_fixed_quota": baseline_metrics, "candidate_fixed_quota": candidate_metrics, "per_fold": per_fold})


if __name__ == "__main__":
    main()
