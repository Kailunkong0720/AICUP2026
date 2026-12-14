"""Train the nested-OOF-selected pairwise-loss ensemble on all labeled panels."""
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
GROUP_CSV = SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv"
MODELS = ROOT / "models" / "pv_pairwise_bceckpt_final"
LOG = ROOT / "logs" / "pv_pairwise_bceckpt_final.log"
SUMMARY = ROOT / "results" / "pv_pairwise_bceckpt_final_training.json"
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
SEED_EPOCHS = {151: 1, 152: 1, 153: 1}
BATCH = 64
LR = 1e-4
WD = 0.01
CONSISTENCY = 0.08
PAIRWISE_WEIGHT = 0.5
PAIR_BATCH = 32

for path in (MODELS, LOG.parent, SUMMARY.parent):
    path.mkdir(parents=True, exist_ok=True)
if LOG.exists():
    LOG.unlink()

sys.path.insert(0, str(WORK))
import hotspot_cls as H
sys.path.insert(0, str(ROOT / "src"))
import train_pv_palette_dg as palette


def log(row):
    line = json.dumps(row, ensure_ascii=False)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_domains(ids):
    with GROUP_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        mapping = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    missing = sorted(set(ids.tolist()) - set(mapping))
    if missing:
        raise RuntimeError(f"missing source groups: {missing[:5]}")
    names = sorted(set(mapping.values()))
    lookup = {name: i for i, name in enumerate(names)}
    return np.asarray([lookup[mapping[i]] for i in ids], dtype=np.int16), names


def make_pair_pools(y, domains, ids):
    pools = {}
    for group in np.unique(domains):
        rows_in_group = np.flatnonzero(domains == group)
        records = []
        for image_id in np.unique(ids[rows_in_group]):
            rows = rows_in_group[ids[rows_in_group] == image_id]
            pos = rows[y[rows] == 1]
            neg = rows[y[rows] == 0]
            if len(pos) and len(neg):
                records.append((pos, neg))
        if records:
            pools[int(group)] = records
    if not pools:
        raise RuntimeError("no same-image positive/negative training pairs")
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
    views_gray = logits[:n_panels].reshape(n_pairs, 2)
    views_color = logits[n_panels:].reshape(n_pairs, 2)
    gray = F.softplus(views_gray[:, 1] - views_gray[:, 0]).mean()
    color = F.softplus(views_color[:, 1] - views_color[:, 0]).mean()
    return 0.5 * (gray + color)


def augment(x):
    x = palette.augment_view(x)
    if random.random() < 0.5:
        h, w = x.shape[1:]
        dx = random.randint(-w // 10, w // 10)
        dy = random.randint(-h // 10, h // 10)
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        x = np.stack([
            cv2.warpAffine(ch, mat, (w, h), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101)
            for ch in x
        ]).astype(np.float32)
    return x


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
        raise RuntimeError("grayscale/pseudo-color panel alignment failed")
    domains, group_names = load_domains(ids)
    pair_pools = make_pair_pools(y, domains, ids)
    palette.H.AUG_EXTRA = "blur,contrast,zoom,sharp"
    all_idx = np.arange(len(y))
    batches = math.ceil(len(all_idx) / BATCH)
    summaries = []

    log({"stage": "data_ready", "panels": len(y), "positives": int(y.sum()),
         "groups": group_names, "pair_groups": [group_names[g] for g in pair_pools],
         "seed_epochs": SEED_EPOCHS})

    for seed, epochs in SEED_EPOCHS.items():
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        random.seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed + 17)
        model = H.build_model(ARCH).to("cuda")
        opt = torch.optim.AdamW(model.parameters(), lr=LR * 0.3, weight_decay=WD)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * batches)
        history = []
        for epoch in range(1, epochs + 1):
            model.train()
            bces, pairs, consistencies, grad_norms = [], [], [], []
            for _ in range(batches):
                pair_idx = balanced_pairs(rng, pair_pools)
                ix = pair_idx.reshape(-1)
                xg = np.stack([augment(Xg[i]) for i in ix])
                xc = np.stack([augment(Xc[i]) for i in ix])
                xb = torch.from_numpy(np.concatenate([xg, xc])).to("cuda")
                yb = torch.from_numpy(np.tile(y[ix].astype(np.float32), 2)).to("cuda")
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    z = model(xb).reshape(-1).float()
                ce = F.binary_cross_entropy_with_logits(z, yb)
                cons = F.smooth_l1_loss(torch.sigmoid(z[:len(ix)]), torch.sigmoid(z[len(ix):]))
                pr = pairwise_loss(z, len(ix))
                loss = ce + PAIRWISE_WEIGHT * pr + CONSISTENCY * cons
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0).detach().cpu())
                opt.step()
                sched.step()
                bces.append(float(ce.detach().cpu()))
                pairs.append(float(pr.detach().cpu()))
                consistencies.append(float(cons.detach().cpu()))
                grad_norms.append(gn)
            row = {"epoch": epoch, "train_bce": float(np.mean(bces)),
                   "train_pairwise_loss": float(np.mean(pairs)),
                   "consistency_loss": float(np.mean(consistencies)),
                   "grad_norm": float(np.mean(grad_norms))}
            history.append(row)
            log({"stage": "final_train", "seed": seed, **row})

        weight_path = MODELS / f"pv_pairwise_bceckpt_all_s{seed}.pt"
        torch.save(model.state_dict(), weight_path)
        summaries.append({"seed": seed, "epochs": epochs, "weights": str(weight_path),
                          "history": history})
        del model, opt, sched
        torch.cuda.empty_cache()

    summary = {
        "arch": ARCH,
        "training": "all labeled panels; same-image pairwise softplus + BCE + paired-view consistency; group-balanced pair sampling",
        "seed_epochs": SEED_EPOCHS,
        "epoch_policy": "per-seed median of minimum-inner-BCE selected epochs across three outer source folds; selected epochs were 9/1/1 for seed 51, median 1",
        "pairwise_weight": PAIRWISE_WEIGHT,
        "consistency_weight": CONSISTENCY,
        "weight_decay": WD,
        "group_names": group_names,
        "source_tree_read_only": str(SOURCE),
        "models": summaries,
        "leaderboard_score": None,
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log({"stage": "complete", "summary": str(SUMMARY), "model_count": len(summaries)})


if __name__ == "__main__":
    main()
