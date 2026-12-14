"""Zero-shot transfer screen for the public JEFFNet PVF-10 checkpoint.

No AIDEA labels are used for adaptation. The external multiclass checkpoint is
evaluated as-is on every cached training panel, with a predeclared fault-vs-
healthy log-odds score and its specific ``hot cell`` class logit. This provides
complete source-group coverage, including the four all-negative groups.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
REPO = ROOT / "experiments" / "JEFFNet"
CACHE = ROOT / "cache" / "pv_color_panel_views_v1.npz"
CHECKPOINT = ROOT / "models" / "public_jeffnet_pvf10_1428.pt"
PAIR_OOF = ROOT / "results" / "pv_pairwise_seed_consensus_oof_scores.npz"
PAIR_META = ROOT / "results" / "pv_size_conditional_rank_oof_features.npz"
OUT_JSON = ROOT / "results" / "pv_jeffnet_pvf10_group_oof.json"
OUT_NPZ = ROOT / "results" / "pv_jeffnet_pvf10_group_oof_scores.npz"

IMAGE_SIZE = 224
BATCH_SIZE = 48
QUOTA_RATE = 900 / 16377
FOLD_GROUPS = {
    0: ("G02", "G06", "G10"),
    1: ("G04",),
    2: ("G01", "G03", "G08", "G09"),
    3: ("G05", "G07", "G11", "G12"),
}


class FusionVitEff(nn.Module):
    """Faithful inference-only copy of the official checkpoint architecture."""

    def __init__(self, vit_encoder: nn.Module, num_classes: int):
        super().__init__()
        self.vit = vit_encoder
        self.vit_projector = nn.Sequential(
            nn.Linear(768, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2)
        )
        self.vit_scaler = nn.Sequential(
            nn.Linear(512, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(512, 512),
        )
        self.effnet = timm.create_model(
            "tf_efficientnetv2_s", pretrained=False, num_classes=0, global_pool="avg"
        )
        eff_dim = self.effnet.num_features
        self.eff_projector = nn.Sequential(
            nn.Linear(eff_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2)
        )
        self.eff_scaler = nn.Sequential(
            nn.Linear(512, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(512, 512),
        )
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.vit(x)
        if z.ndim == 3:
            z = z.mean(dim=1)
        elif z.ndim != 2:
            raise ValueError(f"unexpected JEPA output shape: {tuple(z.shape)}")
        z = self.vit_scaler(self.vit_projector(z))
        f = self.eff_scaler(self.eff_projector(self.effnet(x)))
        fused = torch.cat([f, z], dim=1)
        return self.classifier(fused), fused


def rank01(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    if len(x) < 2:
        return np.full(len(x), 0.5)
    return (rankdata(x, method="average") - 1) / (len(x) - 1)


def metrics(y: np.ndarray, score: np.ndarray) -> dict:
    y = np.asarray(y, dtype=np.uint8)
    score = np.asarray(score, dtype=np.float64)
    if y.sum() == 0 or y.sum() == len(y):
        return {"rows": int(len(y)), "positives": int(y.sum()), "ap": None,
                "auc": None, "top_quota_tp": None, "quota": None}
    k = min(len(y), round(len(y) * QUOTA_RATE))
    sel = np.argsort(-score, kind="stable")[:k]
    return {"rows": int(len(y)), "positives": int(y.sum()),
            "ap": float(average_precision_score(y, score)),
            "auc": float(roc_auc_score(y, score)),
            "top_quota_tp": int(y[sel].sum()), "quota": int(k)}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for JEFFNet inference")
    torch.set_num_threads(8)
    sys.path.insert(0, str(REPO))
    from StoP.src import deit

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    class_names = checkpoint["class_names"]
    checkpoint_epoch = int(checkpoint["epoch"])
    checkpoint_best_val_accuracy = float(checkpoint["best_val_acc"])
    if "healthy panel" not in class_names or "hot cell" not in class_names:
        raise RuntimeError(f"unexpected public checkpoint class names: {class_names}")
    healthy_idx = class_names.index("healthy panel")
    hot_cell_idx = class_names.index("hot cell")
    fault_idx = [i for i in range(len(class_names)) if i != healthy_idx]

    vit = deit.deit_base(img_size=[IMAGE_SIZE], patch_size=16, predictor_embed_dim=384)
    model = FusionVitEff(vit, len(class_names))
    incompat = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    del incompat, checkpoint
    model = model.to("cuda").eval()

    data = np.load(CACHE, allow_pickle=False)
    ids = data["ids"].astype(str)
    y = data["y"].astype(np.uint8)
    # The PVF checkpoint was trained on RGB thermal renders. Use the AIDEA
    # crop's raw radiometric plane replicated into RGB, then apply the
    # official ImageNet normalization and 224x224 resize.
    raw = data["X_color"][:, 2].astype(np.float32)
    raw = np.clip(raw, 0.0, 1.0)
    image_t = torch.from_numpy(raw[:, None]).cuda(non_blocking=True)
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    logits_all = []
    with torch.inference_mode():
        for start in range(0, len(ids), BATCH_SIZE):
            xb = image_t[start:start + BATCH_SIZE].expand(-1, 3, -1, -1)
            xb = F.interpolate(xb, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                                align_corners=False, antialias=True)
            xb = (xb - mean) / std
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, fused = model(xb)
                logits = logits.float()
                fused = fused.float()
            logits_all.append(logits.cpu().numpy())
            if start == 0:
                features_all = []
            features_all.append(fused.cpu().numpy())
    logits = np.concatenate(logits_all).astype(np.float32)
    features = np.concatenate(features_all).astype(np.float32)
    fault_log_odds = (np.logaddexp.reduce(logits[:, fault_idx], axis=1)
                      - logits[:, healthy_idx])
    hot_cell_logit = logits[:, hot_cell_idx]

    with (SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv").open(
            "r", encoding="utf-8-sig", newline="") as f:
        group_map = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    groups = np.asarray([group_map[i] for i in ids])
    group_fold = {g: fold for fold, names in FOLD_GROUPS.items() for g in names}
    folds = np.asarray([group_fold[g] for g in groups], dtype=np.uint8)

    by_group = {}
    for group in sorted(np.unique(groups)):
        ix = groups == group
        by_group[str(group)] = {
            "fault_log_odds": metrics(y[ix], fault_log_odds[ix]),
            "hot_cell_logit": metrics(y[ix], hot_cell_logit[ix]),
        }
    by_fold = {}
    for fold in sorted(FOLD_GROUPS):
        ix = folds == fold
        by_fold[str(fold)] = {
            "groups": list(FOLD_GROUPS[fold]),
            "fault_log_odds": metrics(y[ix], fault_log_odds[ix]),
            "hot_cell_logit": metrics(y[ix], hot_cell_logit[ix]),
        }

    # Exact row-aligned comparison on the three existing model OOF folds only.
    pair = np.load(PAIR_OOF, allow_pickle=False)
    pair_meta = np.load(PAIR_META, allow_pickle=False)
    row_lookup: dict[tuple[str, int], int] = {}
    counts: dict[str, int] = {}
    for i, frame_id in enumerate(ids):
        occ = counts.get(frame_id, 0)
        row_lookup[(frame_id, occ)] = i
        counts[frame_id] = occ + 1
    occ: dict[str, int] = {}
    oof_rows = []
    for frame_id in pair_meta["ids"].astype(str):
        k = occ.get(frame_id, 0)
        oof_rows.append(row_lookup[(frame_id, k)])
        occ[frame_id] = k + 1
    oof_rows = np.asarray(oof_rows, dtype=np.int64)
    if not np.array_equal(y[oof_rows], pair["y"].astype(np.uint8)):
        raise RuntimeError("JEFFNet and pairwise OOF rows are not aligned")

    existing_fold_comparison = {}
    for fold in sorted(np.unique(pair["fold_ids"]).tolist()):
        ix = pair["fold_ids"] == fold
        source_rows = oof_rows[ix]
        existing_fold_comparison[str(int(fold))] = {
            "pairwise_mean_seed_rank": metrics(pair["y"][ix], pair["mean_seed_rank"][ix]),
            "jeffnet_fault_log_odds": metrics(pair["y"][ix], fault_log_odds[source_rows]),
            "jeffnet_hot_cell_logit": metrics(pair["y"][ix], hot_cell_logit[source_rows]),
        }

    result = {
        "method": "official JEFFNet PVF-10 multiclass checkpoint, zero-shot on raw AIDEA panel crop; fault score = logsumexp(non-healthy class logits) - healthy-panel logit",
        "source_checkpoint": "Azimi2kht/JEFFNet/fusion_vit-b_effv2s_staged-finetune_10epoch_1428/best_model.pt",
        "checkpoint_epoch": checkpoint_epoch,
        "checkpoint_best_val_accuracy": checkpoint_best_val_accuracy,
        "checkpoint_class_names": class_names,
        "input": "crop channel 2 (relative crop gray/255) replicated to RGB, resize 224x224, ImageNet mean/std",
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "quota_rate": QUOTA_RATE,
        "standalone_global": {
            "fault_log_odds": metrics(y, fault_log_odds),
            "hot_cell_logit": metrics(y, hot_cell_logit),
        },
        "by_group": by_group,
        "by_fold": by_fold,
        "comparison_on_existing_3_model_oof_folds": existing_fold_comparison,
        "limitations": "External checkpoint uses random within-dataset PVF-10 splits and whole-module RGB thermal renders; AIDEA uses cropped relative-gray panels and source-group splits. This zero-shot screen is independent of AIDEA labels, but any readout/blend must pass complete source-group OOF and fixed-quota checks before a submission is considered.",
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(OUT_NPZ, y=y, ids=ids, groups=groups, folds=folds,
                        features=features,
                        logits=logits, fault_log_odds=fault_log_odds.astype(np.float32),
                        hot_cell_logit=hot_cell_logit.astype(np.float32))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
