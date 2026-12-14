"""Task-aligned binary RaptorMaps pretraining with nested AIDEA group OOF.

Uses only RaptorMaps Hot-Spot/Cell-positive classes and No-Anomaly for source
pretraining, then fine-tunes a binary ranker on inner groups and evaluates each
outer group once. This is an ablation; it does not create a submission.
"""
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
MODEL_DIR = ROOT / "models" / "raptormaps_hotspot_binary_nested"
CACHE = ROOT / "cache" / "raptormaps" / "raptormaps_12class_inputs_v1.npz"
SOURCE_CKPT = MODEL_DIR / "raptormaps_binary_best.pt"
SUMMARY = RESULTS / "pv_raptormaps_hotspot_binary_nested.json"
SCORES = RESULTS / "pv_raptormaps_hotspot_binary_nested_scores.npz"
LOG = LOGS / "pv_raptormaps_hotspot_binary_nested.log"
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
POS_CLASSES = ("Cell", "Cell-Multi", "Hot-Spot", "Hot-Spot-Multi")
NEG_CLASS = "No-Anomaly"
FOLDS = (0, 1, 2)
INNER_FOLD = {0: 2, 1: 2, 2: 1}
SEED = 61873
SOURCE_EPOCHS = 8
TARGET_MAX_EPOCHS = 9
TARGET_PATIENCE = 3
BATCH_SOURCE = 128
BATCH_TARGET = 64  # one step samples 32 positive/negative panel pairs
TARGET_LR = 8e-5

for directory in (RESULTS, LOGS, MODEL_DIR):
    directory.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(ROOT / "src"))
import hotspot_cls as H
import train_pv_palette_dg as palette


def log(obj):
    line = json.dumps(obj, ensure_ascii=False)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def average_precision(y, score):
    y = np.asarray(y, dtype=np.uint8)
    if not y.sum():
        return None
    order = np.argsort(-score, kind="stable")
    z = y[order]
    return float(((np.cumsum(z) / np.arange(1, len(z) + 1)) * z).sum() / z.sum())


def binary_model(pretrained=True):
    import timm
    return timm.create_model(ARCH[5:], pretrained=pretrained, num_classes=2)


def source_metrics(model, X, y, idx):
    model.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(idx), 256):
            xb = torch.from_numpy(np.asarray(X[idx[start:start + 256]], dtype=np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(xb).float()
            scores.append((z[:, 1] - z[:, 0]).cpu().numpy())
    score = np.concatenate(scores)
    pred = score >= 0
    recalls = [float(np.mean(pred[y[idx] == c] == bool(c))) for c in (0, 1)]
    return {"ap": average_precision(y[idx], score), "balanced_accuracy": float(np.mean(recalls)),
            "positive_recall": recalls[1], "negative_recall": recalls[0]}


def source_pretrain(force=False):
    if SOURCE_CKPT.is_file() and not force:
        log({"stage": "source_pretrain_skipped", "checkpoint": str(SOURCE_CKPT)})
        return
    if not CACHE.is_file():
        raise FileNotFoundError(f"Expected existing RaptorMaps cache: {CACHE}")
    data = np.load(CACHE, allow_pickle=False)
    X_all, y_all, classes = data["X"], data["y"], [str(x) for x in data["classes"]]
    class_ids = {name: i for i, name in enumerate(classes)}
    required = set(POS_CLASSES) | {NEG_CLASS}
    if not required.issubset(class_ids):
        raise RuntimeError(f"source taxonomy is missing {sorted(required - set(class_ids))}")
    positive_ids = {class_ids[name] for name in POS_CLASSES}
    negative_id = class_ids[NEG_CLASS]
    selected = np.isin(y_all, list(positive_ids | {negative_id}))
    X = X_all[selected]
    y = np.isin(y_all[selected], list(positive_ids)).astype(np.uint8)
    counts = {"positive": int(y.sum()), "negative": int((y == 0).sum()), "excluded": int((~selected).sum())}
    seed = 26025
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    rng = np.random.default_rng(seed)
    train, valid = [], []
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        n_valid = max(1, round(len(idx) * 0.12))
        valid.extend(idx[:n_valid]); train.extend(idx[n_valid:])
    train, valid = np.asarray(train, dtype=np.int64), np.asarray(valid, dtype=np.int64)
    class_count = np.bincount(y[train], minlength=2)
    sample_p = 1.0 / class_count[y[train]].astype(np.float64)
    sample_p /= sample_p.sum()
    model = binary_model(pretrained=True).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=0.02)
    batches = math.ceil(len(train) / BATCH_SOURCE)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2.5e-4,
                                                     total_steps=SOURCE_EPOCHS * batches)
    best_ap = -1.0
    for epoch in range(1, SOURCE_EPOCHS + 1):
        model.train()
        sampled = rng.choice(train, size=len(train), replace=True, p=sample_p)
        losses = []
        for start in range(0, len(sampled), BATCH_SOURCE):
            idx = sampled[start:start + BATCH_SOURCE]
            xb = torch.from_numpy(np.asarray(X[idx], dtype=np.float32)).cuda()
            # Photometric changes are applied consistently to all three channels.
            raw = xb[:, 2:3]
            gain = torch.empty((len(idx), 1, 1, 1), device="cuda").uniform_(0.78, 1.22)
            bias = torch.empty((len(idx), 1, 1, 1), device="cuda").uniform_(-0.08, 0.08)
            raw = (raw * gain + bias).clamp(0, 1)
            median = raw.flatten(1).median(dim=1).values.view(-1, 1, 1, 1)
            std = raw.flatten(1).std(dim=1).view(-1, 1, 1, 1) + 1e-3
            dev = raw - median
            local = dev / (dev.abs().flatten(1).amax(dim=1).view(-1, 1, 1, 1) + 1e-3)
            z = (dev / std / 3.0).clamp(-3, 3)
            xb = torch.cat([z, local, raw], dim=1)
            hf = torch.rand(len(idx), device="cuda") < 0.5
            vf = torch.rand(len(idx), device="cuda") < 0.5
            if hf.any(): xb[hf] = xb[hf].flip(-1)
            if vf.any(): xb[vf] = xb[vf].flip(-2)
            yb = torch.from_numpy(y[idx].astype(np.int64)).cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = F.cross_entropy(logits.float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step(); scheduler.step()
            losses.append(float(loss.detach()))
        metrics = source_metrics(model, X, y, valid)
        row = {"stage": "source_binary", "epoch": epoch, "train_ce": float(np.mean(losses)), **metrics}
        log(row)
        if metrics["ap"] > best_ap:
            best_ap = metrics["ap"]
            torch.save(model.state_dict(), SOURCE_CKPT)
    log({"stage": "source_binary_done", "class_counts": counts, "classes": sorted(required),
         "best_validation_ap": best_ap, "checkpoint": str(SOURCE_CKPT)})


def group_domains(ids):
    import csv
    with (SOURCE / "SolarDefectDataset_supplement" / "train_groups.csv").open(
            "r", encoding="utf-8-sig", newline="") as stream:
        mapping = {row["frame_id"]: row["group"] for row in csv.DictReader(stream)}
    missing = sorted(set(ids.tolist()) - set(mapping))
    if missing:
        raise RuntimeError(f"missing group metadata: {missing[:5]}")
    names = sorted(set(mapping.values()))
    lookup = {name: i for i, name in enumerate(names)}
    return np.asarray([lookup[mapping[item]] for item in ids], dtype=np.int16)


def make_pair_pools(idx, y, domains, ids):
    pools = {}
    for domain in sorted(np.unique(domains[idx]).tolist()):
        domain_idx = idx[domains[idx] == domain]
        records = []
        for image_id in np.unique(ids[domain_idx]):
            rows = domain_idx[ids[domain_idx] == image_id]
            pos, neg = rows[y[rows] == 1], rows[y[rows] == 0]
            if len(pos) and len(neg):
                records.append((pos, neg))
        if records:
            pools[int(domain)] = records
    if not pools:
        raise RuntimeError("no same-image positive/negative panels in training split")
    return pools


def draw_pairs(rng, pools, count=32):
    domains = sorted(pools)
    slots = [count // len(domains)] * len(domains)
    for i in range(count - sum(slots)):
        slots[i] += 1
    pairs = []
    for domain, n in zip(domains, slots):
        records = pools[domain]
        for _ in range(n):
            pos, neg = records[int(rng.integers(len(records)))]
            pairs.append((int(rng.choice(pos)), int(rng.choice(neg))))
    return np.asarray(pairs, dtype=np.int64)


def predict(model, x):
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(x), 384):
            xb = torch.from_numpy(np.asarray(x[start:start + 384], dtype=np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).float()
            values.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
    return np.concatenate(values) if values else np.zeros(0, dtype=np.float32)


def fit_target(fold, stage, train_idx, y, domains, ids, Xg, Xc, epochs, val_idx=None):
    seed = SEED + fold * 100 + (0 if stage == "inner" else 1000)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    random.seed(seed); np.random.seed(seed)
    model = binary_model(pretrained=False).cuda()
    model.load_state_dict(torch.load(SOURCE_CKPT, map_location="cpu", weights_only=True), strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=TARGET_LR, weight_decay=0.01)
    batches = math.ceil(len(train_idx) / BATCH_TARGET)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=TARGET_LR,
                                                     total_steps=max(1, epochs * batches))
    rng = np.random.default_rng(seed + 17)
    pools = make_pair_pools(train_idx, y, domains, ids)
    best_ap, best_state, stale, history = -1.0, None, 0, []
    for epoch in range(1, epochs + 1):
        model.train(); losses = []; pair_losses = []; consistency_losses = []
        for _ in range(batches):
            pairs = draw_pairs(rng, pools)
            idx = pairs.reshape(-1)
            gray = np.stack([palette.augment_view(Xg[i]) for i in idx]).astype(np.float32)
            color = np.stack([palette.augment_view(Xc[i]) for i in idx]).astype(np.float32)
            xb = torch.from_numpy(np.concatenate([gray, color], axis=0)).cuda()
            target = torch.from_numpy(np.tile(y[idx].astype(np.float32), 2)).cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).float()
                z = logits[:, 1] - logits[:, 0]
            n = len(idx)
            bce = F.binary_cross_entropy_with_logits(z, target)
            zg, zc = z[:n].reshape(-1, 2), z[n:].reshape(-1, 2)
            pair = 0.5 * (F.softplus(zg[:, 1] - zg[:, 0]).mean() +
                          F.softplus(zc[:, 1] - zc[:, 0]).mean())
            consistency = F.smooth_l1_loss(torch.sigmoid(z[:n]), torch.sigmoid(z[n:]))
            loss = bce + 0.5 * pair + 0.08 * consistency
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step(); scheduler.step()
            losses.append(float(bce.detach())); pair_losses.append(float(pair.detach()))
            consistency_losses.append(float(consistency.detach()))
        row = {"epoch": epoch, "bce": float(np.mean(losses)),
               "pairwise": float(np.mean(pair_losses)), "consistency": float(np.mean(consistency_losses))}
        if val_idx is not None:
            score = predict(model, Xc[val_idx])
            row["inner_ap"] = average_precision(y[val_idx], score)
            if row["inner_ap"] is not None and row["inner_ap"] > best_ap:
                best_ap = row["inner_ap"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
        history.append(row)
        log({"stage": f"target_{stage}", "fold": fold, **row})
        if val_idx is not None and epoch >= 4 and stale >= TARGET_PATIENCE:
            break
    if val_idx is not None:
        if best_state is None:
            raise RuntimeError(f"no inner checkpoint selected for fold {fold}")
        model.load_state_dict(best_state, strict=True)
        return model, {"selected_epoch": int(np.argmax([h.get("inner_ap", -1) for h in history]) + 1),
                       "best_inner_ap": float(best_ap), "history": history}
    return model, {"final_epoch": epochs, "history": history}


def quota_metrics(y, guard, incumbent, candidate, fold_ids, alpha):
    n = len(y)
    quota = max(1, round(n * 900 / 16377))
    core = min(quota, round(quota * 790 / 900))
    pool = max(core, min(n, round(n * 1400 / 16377)))
    order = np.argsort(-guard, kind="stable")
    base_order = order
    avail = base_order[core:pool]
    mixed = (1 - alpha) * incumbent + alpha * candidate
    selected = np.r_[base_order[:core], avail[np.argsort(-mixed[avail], kind="stable")[:quota - core]]]
    return {"tp": int(np.asarray(y)[selected].sum()), "quota": quota,
            "fold_tp": [int(np.asarray(y)[selected[fold_ids[selected] == f]].sum()) for f in (0, 1, 2)]}


def nested_oof():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(8); torch.backends.cudnn.benchmark = True
    H.set_crop(64, 96); H.set_margin(0)
    palette.H.AUG_EXTRA = "blur,contrast,zoom,sharp"
    Xg, y, ids = H.load_dataset()
    Xc, yc, idc = palette.load_color_views()
    y = y.astype(np.uint8); ids = ids.astype(str)
    if not np.array_equal(y, yc.astype(np.uint8)) or not np.array_equal(ids, idc.astype(str)):
        raise RuntimeError("gray/color dataset alignment mismatch")
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    fold_ids = np.full(len(y), 255, dtype=np.uint8)
    for fold, image_ids in foldmap.items():
        fold_ids[np.isin(ids, image_ids)] = int(fold)
    if np.any(fold_ids == 255):
        raise RuntimeError("unassigned target rows")
    domains = group_domains(ids)
    base = np.load(RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz", allow_pickle=False)
    base_idx = np.concatenate([np.flatnonzero(np.isin(ids, foldmap[str(f)])) for f in FOLDS])
    ycv = y[base_idx]
    if not np.array_equal(ycv, base["y"].astype(np.uint8)):
        raise RuntimeError("OOF target labels do not match incumbent rank rows")
    foldcv = fold_ids[base_idx]
    incumbent = base["incumbent_rank"].astype(np.float64)
    guard = base["claude_rank"].astype(np.float64)
    raw = np.full(len(base_idx), np.nan, dtype=np.float32)
    ref_pos = {int(row): j for j, row in enumerate(base_idx)}
    fold_results = []
    for fold in FOLDS:
        outer_train = np.flatnonzero(fold_ids != fold)
        outer_val = np.flatnonzero(fold_ids == fold)
        inner_fold = INNER_FOLD[fold]
        inner_val = outer_train[fold_ids[outer_train] == inner_fold]
        inner_train = np.setdiff1d(outer_train, inner_val, assume_unique=True)
        if not y[inner_val].sum() or not y[inner_train].sum():
            raise RuntimeError(f"invalid inner split fold={fold} inner_fold={inner_fold}")
        log({"stage": "split", "outer_fold": fold, "inner_fold": inner_fold,
             "inner_train_n": len(inner_train), "inner_val_n": len(inner_val),
             "outer_val_n": len(outer_val), "outer_val_pos": int(y[outer_val].sum())})
        inner_model, selected = fit_target(fold, "inner", inner_train, y, domains, ids,
                                           Xg, Xc, TARGET_MAX_EPOCHS, inner_val)
        epochs = selected["selected_epoch"]
        del inner_model; torch.cuda.empty_cache()
        final_model, final_info = fit_target(fold, "final", outer_train, y, domains, ids,
                                             Xg, Xc, epochs, None)
        score = predict(final_model, Xc[outer_val])
        positions = [ref_pos[int(i)] for i in outer_val if int(i) in ref_pos]
        if len(positions) != len(outer_val):
            raise RuntimeError("outer validation rows not aligned to OOF reference")
        raw[positions] = score
        fold_results.append({"outer_fold": fold, "inner_fold": inner_fold,
                             "selected_epoch": epochs, "best_inner_ap": selected["best_inner_ap"],
                             "outer_ap": average_precision(y[outer_val], score),
                             "outer_positive_count": int(y[outer_val].sum()),
                             "inner_history": selected["history"], "final_history": final_info["history"]})
        log({"stage": "outer_complete", "outer_fold": fold, "selected_epoch": epochs,
             "outer_ap": fold_results[-1]["outer_ap"]})
        del final_model; torch.cuda.empty_cache()
    if np.isnan(raw).any():
        raise RuntimeError("incomplete nested OOF scores")
    model_rank = np.empty_like(raw, dtype=np.float64)
    for fold in FOLDS:
        mask = foldcv == fold
        model_rank[mask] = rank01(raw[mask])
    baseline = quota_metrics(ycv, guard, incumbent, incumbent, foldcv, 0.0)
    blends = {str(alpha): quota_metrics(ycv, guard, incumbent, model_rank, foldcv, alpha)
              for alpha in (0.02, 0.05, 0.10, 0.20, 0.30)}
    out = {"method": "binary RaptorMaps pretraining on hotspot-related classes vs No-Anomaly; target ConvNeXt fine-tuning with pairwise BCE and paired-view consistency; nested group OOF",
           "seed": SEED, "source_checkpoint": str(SOURCE_CKPT), "target_epochs_max": TARGET_MAX_EPOCHS,
           "inner_fold_by_outer_fold": {str(k): v for k, v in INNER_FOLD.items()},
           "folds": fold_results, "baseline_incumbent": baseline, "model_blends": blends,
           "caveat": "one seed and three positive-bearing source folds; OOF fixed-quota results are not leaderboard scores"}
    SUMMARY.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(SCORES, y=ycv, fold_ids=foldcv, raw_oof=raw, rank_oof=model_rank,
                        guard_rank=guard, incumbent_rank=incumbent)
    log({"stage": "nested_oof_done", "baseline": baseline, "blends": blends,
         "summary": str(SUMMARY), "scores": str(SCORES)})


def main():
    if LOG.exists():
        LOG.unlink()
    started = time.time()
    force = "force=1" in sys.argv
    mode = next((arg.split("=", 1)[1] for arg in sys.argv[1:] if arg.startswith("mode=")), "all")
    if mode in ("all", "pretrain"):
        source_pretrain(force=force)
    if mode in ("all", "target"):
        nested_oof()
    log({"stage": "run_done", "mode": mode, "minutes": round((time.time() - started) / 60, 2)})


if __name__ == "__main__":
    main()
