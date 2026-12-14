"""Nested holdout audit of the omitted all-negative source fold.

Fold 3 is never used for fitting or epoch selection. Epoch selection uses fold
2 inside folds 0+1; the final model is refit on folds 0+1+2, then scores fold
3. This measures false-positive behavior only and does not claim a global
fixed-quota candidate comparison because incumbent guard OOF scores for fold 3
are unavailable.
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "pv_pairwise_fold3_negative_audit"
LOG = ROOT / "logs" / "pv_pairwise_fold3_negative_audit.log"
OUT_JSON = RESULTS / "pv_pairwise_fold3_negative_audit.json"
OUT_NPZ = RESULTS / "pv_pairwise_fold3_negative_audit_scores.npz"
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
OUTER_FOLD = 3
INNER_FOLD = 2
MAX_EPOCHS = 9
PATIENCE = 3
BATCH = 64
LR = 1e-4
WD = 0.01
PAIRWISE_WEIGHT = 0.5
CONSISTENCY = 0.08
PAIR_BATCH = 32
SIM_THRESHOLD = 0.95
QUOTA_RATE = 900 / 16377

for p in (RESULTS, MODELS, LOG.parent):
    p.mkdir(parents=True, exist_ok=True)
if LOG.exists():
    LOG.unlink()

sys.path.insert(0, str(WORK))
import hotspot_cls as H  # noqa: E402
sys.path.insert(0, str(ROOT / "src"))
import train_pv_palette_dg as palette  # noqa: E402


def log(obj: dict) -> None:
    line = json.dumps(obj, ensure_ascii=False)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_domains(ids: np.ndarray) -> tuple[np.ndarray, list[str]]:
    import csv
    path = SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        mapping = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    names = sorted(set(mapping.values()))
    lookup = {name: i for i, name in enumerate(names)}
    return np.asarray([lookup[mapping[i]] for i in ids], np.int16), names


def make_pair_pools(idx: np.ndarray, y: np.ndarray, domains: np.ndarray,
                    ids: np.ndarray) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
    pools = {}
    for group in sorted(np.unique(domains[idx]).tolist()):
        group_idx = idx[domains[idx] == group]
        records = []
        for image_id in np.unique(ids[group_idx]):
            rows = group_idx[ids[group_idx] == image_id]
            pos, neg = rows[y[rows] == 1], rows[y[rows] == 0]
            if len(pos) and len(neg):
                records.append((pos, neg))
        if records:
            pools[int(group)] = records
    if not pools:
        raise RuntimeError("training split contains no same-image positive/negative pairs")
    return pools


def balanced_pairs(rng: np.random.Generator, pools: dict) -> np.ndarray:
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


def pairwise_loss(logits: torch.Tensor, n_panels: int) -> torch.Tensor:
    n_pairs = n_panels // 2
    gray = logits[:n_panels].reshape(n_pairs, 2)
    color = logits[n_panels:].reshape(n_pairs, 2)
    return 0.5 * (F.softplus(gray[:, 1] - gray[:, 0]).mean()
                  + F.softplus(color[:, 1] - color[:, 0]).mean())


def augment(x: np.ndarray) -> np.ndarray:
    x = palette.augment_view(x)
    if random.random() < 0.5:
        h, w = x.shape[1:]
        dx = random.randint(-w // 10, w // 10)
        dy = random.randint(-h // 10, h // 10)
        import cv2
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        x = np.stack([
            cv2.warpAffine(ch, mat, (w, h), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101) for ch in x
        ]).astype(np.float32)
    return x


def infer(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(x), 384):
            xb = torch.from_numpy(np.asarray(x[start:start + 384], np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).reshape(-1).float()
            output.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(output)


def train(stage: str, train_idx: np.ndarray, y: np.ndarray, domains: np.ndarray,
          ids: np.ndarray, xg: np.ndarray, xc: np.ndarray, epochs: int,
          val_idx: np.ndarray | None = None) -> tuple[torch.nn.Module, dict]:
    seed = 47 + OUTER_FOLD * 100 + (0 if stage == "inner" else 1000)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    rng_np = np.random.default_rng(seed + 17)
    model = H.build_model(ARCH).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR * 0.3, weight_decay=WD)
    batches = math.ceil(len(train_idx) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=epochs * batches
    )
    pools = make_pair_pools(train_idx, y, domains, ids)
    best_ap = -1.0
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    log({"stage": "start", "name": stage, "train_rows": int(len(train_idx)),
         "train_positives": int(y[train_idx].sum()), "epochs": int(epochs),
         "steps_per_epoch": int(batches), "val_rows": int(len(val_idx)) if val_idx is not None else 0,
         "val_positives": int(y[val_idx].sum()) if val_idx is not None else None})

    for epoch in range(1, epochs + 1):
        model.train()
        loss_hist, bce_hist = [], []
        for _ in range(batches):
            pair_idx = balanced_pairs(rng_np, pools)
            ix = pair_idx.reshape(-1)
            x_gray = np.stack([augment(xg[i]) for i in ix])
            x_color = np.stack([augment(xc[i]) for i in ix])
            xb = torch.from_numpy(np.concatenate([x_gray, x_color])).cuda()
            y0 = torch.from_numpy(y[ix].astype(np.float32)).cuda()
            yb = torch.cat([y0, y0])
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(xb).reshape(-1).float()
            logits_gray, logits_color = z[:len(ix)], z[len(ix):]
            bce = 0.5 * (F.binary_cross_entropy_with_logits(logits_gray, y0)
                         + F.binary_cross_entropy_with_logits(logits_color, y0))
            consistency = F.smooth_l1_loss(torch.sigmoid(logits_gray),
                                           torch.sigmoid(logits_color))
            ranking = pairwise_loss(z, len(ix))
            loss = bce + PAIRWISE_WEIGHT * ranking + CONSISTENCY * consistency
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_hist.append(float(loss.detach().cpu()))
            bce_hist.append(float(bce.detach().cpu()))

        row = {"epoch": epoch, "loss": float(np.mean(loss_hist)),
               "train_bce": float(np.mean(bce_hist))}
        if val_idx is not None:
            pred = infer(model, xc[val_idx])
            from sklearn.metrics import average_precision_score
            ap = float(average_precision_score(y[val_idx], pred)) if y[val_idx].sum() else None
            row["inner_ap"] = ap
            if ap is not None and ap > best_ap:
                best_ap = ap
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
        history.append(row)
        log({"stage": "epoch", "name": stage, **row})
        if val_idx is not None and epoch >= 4 and stale >= PATIENCE:
            log({"stage": "early_stop", "name": stage, "epoch": epoch,
                 "best_epoch": best_epoch, "best_inner_ap": best_ap})
            break

    if val_idx is not None:
        if best_state is None:
            raise RuntimeError("inner fold failed to select an epoch")
        model.load_state_dict(best_state)
        torch.save(best_state, MODELS / "erm_fold3_inner_best.pt")
        return model, {"best_epoch": best_epoch, "best_inner_ap": best_ap,
                       "history": history}
    torch.save(model.state_dict(), MODELS / f"erm_fold3_final_epoch{epochs}.pt")
    return model, {"final_epoch": epochs, "history": history}


def top1_same_group_raw_crop(x: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import torch
    features = x[:, 2].astype(np.float32).reshape(len(x), -1)
    features -= features.mean(axis=1, keepdims=True)
    features /= np.linalg.norm(features, axis=1, keepdims=True).clip(1e-8)
    bank = torch.from_numpy(np.ascontiguousarray(features)).cuda()
    sims = np.full(len(x), -np.inf, dtype=np.float32)
    neigh = np.full(len(x), -1, dtype=np.int64)
    ids = ids.astype(str)
    for start in range(0, len(x), 256):
        q = torch.from_numpy(np.ascontiguousarray(features[start:start + 256])).cuda()
        sim = q @ bank.T
        same_frame = ids[start:start + len(q), None] == ids[None, :]
        sim.masked_fill_(torch.from_numpy(same_frame).cuda(), -torch.inf)
        val, ix = sim.max(dim=1)
        sims[start:start + len(q)] = val.cpu().numpy()
        neigh[start:start + len(q)] = ix.cpu().numpy()
    return sims, neigh


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    H.set_crop(64, 96)
    H.set_margin(0)
    xg, y, ids = H.load_dataset()
    xc, yc, idc = palette.load_color_views()
    y = y.astype(np.uint8)
    ids = ids.astype(str)
    if not np.array_equal(y, yc.astype(np.uint8)) or not np.array_equal(ids, idc.astype(str)):
        raise RuntimeError("gray and pseudo-color cache rows do not align")
    fold_map = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    fold_ids = np.full(len(y), 255, dtype=np.uint8)
    for fold, images in fold_map.items():
        fold_ids[np.isin(ids, images)] = int(fold)
    if np.any(fold_ids == 255):
        raise RuntimeError("some training rows have no fold assignment")
    domains, group_names = load_domains(ids)
    palette.H.AUG_EXTRA = "blur,contrast,zoom,sharp"

    outer_train = np.flatnonzero(fold_ids != OUTER_FOLD)
    outer_val = np.flatnonzero(fold_ids == OUTER_FOLD)
    inner_val = outer_train[fold_ids[outer_train] == INNER_FOLD]
    inner_train = outer_train[fold_ids[outer_train] != INNER_FOLD]
    if y[outer_val].sum() != 0 or y[inner_val].sum() == 0:
        raise RuntimeError("expected a negative-only outer fold and positive inner fold")

    inner_model, selection = train("inner", inner_train, y, domains, ids,
                                   xg, xc, MAX_EPOCHS, inner_val)
    del inner_model
    torch.cuda.empty_cache()
    final_model, final = train("final", outer_train, y, domains, ids,
                               xg, xc, selection["best_epoch"], None)
    score = infer(final_model, xc[outer_val]).astype(np.float32)

    # Every selected row is a false positive in this fold; count how the fixed
    # raw-crop max-pooling rule moves the local top-rate list.
    top_images = ids[outer_val]
    crop_sim, crop_neighbor_local = top1_same_group_raw_crop(xc[outer_val], top_images)
    from scipy.stats import rankdata
    own_rank = (rankdata(score, method="average") - 1) / max(len(score) - 1, 1)
    neighbor_rank = own_rank[crop_neighbor_local]
    apply = crop_sim >= SIM_THRESHOLD
    pooled_rank = np.where(apply, np.maximum(own_rank, neighbor_rank), own_rank)
    quota = round(len(outer_val) * QUOTA_RATE)
    base_selected = np.argsort(-own_rank, kind="stable")[:quota]
    pooled_selected = np.argsort(-pooled_rank, kind="stable")[:quota]
    changed = int(len(set(base_selected.tolist()) ^ set(pooled_selected.tolist())))

    out = {
        "method": "same nested pairwise BCE+ranking training protocol, outer fold 3 held out; fold 2 inner validation for epoch selection; raw-crop max-pool false-positive audit",
        "outer_fold": OUTER_FOLD,
        "outer_rows": int(len(outer_val)),
        "outer_positives": int(y[outer_val].sum()),
        "outer_groups": sorted(set(group_names[d] for d in np.unique(domains[outer_val]))),
        "inner_fold": INNER_FOLD,
        "inner_train_rows": int(len(inner_train)),
        "inner_train_positives": int(y[inner_train].sum()),
        "inner_validation_rows": int(len(inner_val)),
        "inner_validation_positives": int(y[inner_val].sum()),
        "selected_epoch": int(selection["best_epoch"]),
        "inner_best_ap": float(selection["best_inner_ap"]),
        "final_history": final["history"],
        "raw_pairwise_score": {
            "mean": float(score.mean()), "p95": float(np.quantile(score, 0.95)),
            "p99": float(np.quantile(score, 0.99)),
            "max": float(score.max()),
        },
        "raw_crop_maxpool": {
            "threshold": SIM_THRESHOLD,
            "matched_rows": int(apply.sum()),
            "match_fraction": float(apply.mean()),
            "local_quota": int(quota),
            "selected_rows_changed_vs_pairwise": changed // 2,
            "selected_rows_added": int(len(set(pooled_selected) - set(base_selected))),
            "selected_rows_removed": int(len(set(base_selected) - set(pooled_selected))),
            "label_hits": 0,
        },
        "limitation": "Fold 3 is all-negative, so this evaluates false-positive score behavior only. Incumbent guard/blend OOF ranks are missing on these rows; this does not complete the global quota comparison or validate a submission.",
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(OUT_NPZ, ids=ids[outer_val], y=y[outer_val],
                        groups=np.asarray([group_names[d] for d in domains[outer_val]]),
                        scores=score, crop_similarity=crop_sim,
                        crop_neighbor_local=crop_neighbor_local,
                        crop_maxpooled_rank=pooled_rank)
    log({"stage": "complete", **{k: v for k, v in out.items()
                                  if k not in ("final_history",)}})
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
