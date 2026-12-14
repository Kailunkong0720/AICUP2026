"""Nested source-group OOF test of DCAug-style wide-augmentation rejection."""
import copy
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
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "pv_nested_group_dcaug"
LOG = ROOT / "logs" / "pv_nested_group_dcaug.log"
ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
SEED = 51
FOLDS = (0, 1, 2)
INNER_FOLD = {0: 2, 1: 2, 2: 1}
MAX_EPOCHS = 9
PATIENCE = 3
BATCH = 64
LR = 1e-4
WD = 0.01
CONSISTENCY = 0.08
PAIRWISE_WEIGHT = 0.5
PAIR_BATCH = 32
DC_AUG_LAMBDA = 0.5
EMA_BETA = 0.99
WIDE_OPS = ("gamma", "contrast", "noise", "translate", "zoom", "blur", "sharp")

for path in (RESULTS, MODELS, LOG.parent):
    path.mkdir(parents=True, exist_ok=True)
if LOG.exists():
    LOG.unlink()

sys.path.insert(0, str(WORK))
import hotspot_cls as H
sys.path.insert(0, str(ROOT / "src"))
import train_pv_palette_dg as palette
from eval_pv_group_crossfit_stack_oof import quota_metrics, rank01


def log(row):
    line = json.dumps(row, ensure_ascii=False)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def metrics(y, prediction):
    y = np.asarray(y, dtype=np.uint8)
    prediction = np.asarray(prediction, dtype=np.float64)
    p = np.clip(prediction, 1e-7, 1 - 1e-7)
    ap = palette.average_precision(y, prediction) if y.sum() else None
    return {"n": int(len(y)), "positives": int(y.sum()), "ap": float(ap) if ap is not None else None,
            "bce": float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))}


def load_domains(ids):
    with GROUP_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        mapping = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    missing = sorted(set(ids.tolist()) - set(mapping))
    if missing:
        raise RuntimeError(f"missing source groups: {missing[:5]}")
    names = sorted(set(mapping.values()))
    lookup = {name: i for i, name in enumerate(names)}
    return np.asarray([lookup[mapping[i]] for i in ids], dtype=np.int16), names


def make_pair_pools(idx, y, domains, ids):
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
        raise RuntimeError("no same-image positive/negative pairs in training split")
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


def weak_augment(x):
    return palette.augment_view(np.asarray(x, dtype=np.float32).copy())


def wide_augment(weak):
    x = np.asarray(weak, dtype=np.float32).copy()
    op = random.choice(WIDE_OPS)
    h, w = x.shape[1:]
    if op == "gamma":
        raw = np.clip(x[2], 0.0, 1.0)
        mapped = np.power(raw, random.uniform(0.42, 1.85))
        x[2] = mapped
        local = mapped - float(np.median(mapped))
        x[1] = local / (np.abs(local).max() + 1e-3)
    elif op == "contrast":
        x[0] = x[0] * random.uniform(0.5, 1.6) + random.uniform(-0.5, 0.5)
        x[2] = np.clip(x[2], 0, 1) ** random.uniform(0.5, 1.8) * random.uniform(0.5, 1.5)
    elif op == "noise":
        x[0] += np.random.normal(0, random.uniform(0.025, 0.075), x[0].shape).astype(np.float32)
        x[1] += np.random.normal(0, random.uniform(0.02, 0.06), x[1].shape).astype(np.float32)
    elif op == "translate":
        dx, dy = random.randint(-w // 5, w // 5), random.randint(-h // 5, h // 5)
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        x = np.stack([cv2.warpAffine(ch, mat, (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT_101) for ch in x])
    elif op == "zoom":
        scale = random.uniform(0.72, 1.28)
        mat = np.float32([[scale, 0, (1 - scale) * w / 2],
                          [0, scale, (1 - scale) * h / 2]])
        x = np.stack([cv2.warpAffine(ch, mat, (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT_101) for ch in x])
    elif op == "blur":
        scale = random.uniform(0.25, 0.65)
        small = [cv2.resize(ch, (max(4, int(w * scale)), max(4, int(h * scale))),
                            interpolation=cv2.INTER_AREA) for ch in x]
        x = np.stack([cv2.resize(ch, (w, h), interpolation=cv2.INTER_LINEAR) for ch in small])
    elif op == "sharp":
        amount = random.uniform(0.6, 1.4)
        for ch in (0, 2):
            x[ch] = x[ch] + amount * (x[ch] - cv2.GaussianBlur(x[ch], (0, 0), 1.2))
    return np.clip(x, -3.0, 3.0).astype(np.float32, copy=False), op


def logits_for(model, X, batch=128):
    was_training = model.training
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(X), batch):
            xb = torch.from_numpy(np.asarray(X[start:start + batch], dtype=np.float32)).to("cuda")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(xb).reshape(-1).float()
            out.append(z.cpu())
    if was_training:
        model.train()
    return torch.cat(out).to("cuda") if out else torch.empty(0, device="cuda")


def infer(model, X):
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(X), 384):
            xb = torch.from_numpy(np.asarray(X[start:start + 384], dtype=np.float32)).to("cuda")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(xb).reshape(-1).float()
            out.append(torch.sigmoid(z).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def update_ema(teacher, student):
    with torch.no_grad():
        student_params = dict(student.named_parameters())
        for name, target in teacher.named_parameters():
            target.mul_(EMA_BETA).add_(student_params[name], alpha=1.0 - EMA_BETA)
        student_buffers = dict(student.named_buffers())
        for name, target in teacher.named_buffers():
            if name in student_buffers:
                target.copy_(student_buffers[name])


def pairwise_loss(logits, n_panels):
    n_pairs = n_panels // 2
    gray = logits[:n_panels].reshape(n_pairs, 2)
    color = logits[n_panels:].reshape(n_pairs, 2)
    return 0.5 * (F.softplus(gray[:, 1] - gray[:, 0]).mean() +
                  F.softplus(color[:, 1] - color[:, 0]).mean())


def fit(fold, stage, train_idx, y, domains, ids, Xg, Xc, epochs, val_idx=None):
    seed = SEED + fold * 100 + (0 if stage == "inner" else 1000)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    student = H.build_model(ARCH).to("cuda")
    teacher = copy.deepcopy(student).to("cuda").eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=LR * 0.3, weight_decay=WD)
    batches = math.ceil(len(train_idx) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * batches)
    rng = np.random.default_rng(seed + 17)
    pair_pools = make_pair_pools(train_idx, y, domains, ids)
    best_ap, best_epoch, best_state, stale = -1.0, 0, None, 0
    history = []

    for epoch in range(1, epochs + 1):
        student.train()
        bces, pair_losses, consistency_losses, wide_rates, grad_norms = [], [], [], [], []
        weak_rewards, wide_rewards, accepted_ops = [], [], {op: 0 for op in WIDE_OPS}
        for _ in range(batches):
            pair_idx = balanced_pairs(rng, pair_pools)
            ix = pair_idx.reshape(-1)
            xg_w = np.stack([weak_augment(Xg[i]) for i in ix])
            xc_w = np.stack([weak_augment(Xc[i]) for i in ix])
            xg_s, xc_s, ops = [], [], []
            for x in xg_w:
                transformed, op = wide_augment(x)
                xg_s.append(transformed)
                ops.append(op)
            for x in xc_w:
                transformed, op = wide_augment(x)
                xc_s.append(transformed)
                ops.append(op)
            xg_s, xc_s = np.stack(xg_s), np.stack(xc_s)
            weak_x = np.concatenate([xg_w, xc_w])
            wide_x = np.concatenate([xg_s, xc_s])
            targets = torch.from_numpy(np.tile(y[ix].astype(np.float32), 2)).to("cuda")

            # DCAug label reward: prefer diversity from the current student while
            # penalizing semantic loss under the EMA teacher.
            student_weak = logits_for(student, weak_x)
            student_wide = logits_for(student, wide_x)
            teacher_weak = logits_for(teacher, weak_x)
            teacher_wide = logits_for(teacher, wide_x)
            bce_student_weak = F.binary_cross_entropy_with_logits(student_weak, targets, reduction="none")
            bce_student_wide = F.binary_cross_entropy_with_logits(student_wide, targets, reduction="none")
            bce_teacher_weak = F.binary_cross_entropy_with_logits(teacher_weak, targets, reduction="none")
            bce_teacher_wide = F.binary_cross_entropy_with_logits(teacher_wide, targets, reduction="none")
            reward_weak = ((1 - DC_AUG_LAMBDA) * bce_student_weak -
                           DC_AUG_LAMBDA * bce_teacher_weak)
            reward_wide = ((1 - DC_AUG_LAMBDA) * bce_student_wide -
                           DC_AUG_LAMBDA * bce_teacher_wide)
            use_wide = reward_wide >= reward_weak
            chosen = np.where(use_wide.cpu().numpy()[:, None, None, None], wide_x, weak_x).astype(np.float32)
            wide_rates.append(float(use_wide.float().mean().cpu()))
            weak_rewards.append(float(reward_weak.mean().cpu()))
            wide_rewards.append(float(reward_wide.mean().cpu()))
            for op, accepted in zip(ops, use_wide.cpu().numpy()):
                if accepted:
                    accepted_ops[op] += 1

            xb = torch.from_numpy(chosen).to("cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = student(xb).reshape(-1).float()
            ce = F.binary_cross_entropy_with_logits(z, targets)
            consistency = F.smooth_l1_loss(torch.sigmoid(z[:len(ix)]), torch.sigmoid(z[len(ix):]))
            pair = pairwise_loss(z, len(ix))
            loss = ce + PAIRWISE_WEIGHT * pair + CONSISTENCY * consistency
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0).detach().cpu())
            opt.step()
            sched.step()
            update_ema(teacher, student)
            bces.append(float(ce.detach().cpu()))
            pair_losses.append(float(pair.detach().cpu()))
            consistency_losses.append(float(consistency.detach().cpu()))
            grad_norms.append(grad_norm)

        row = {
            "epoch": epoch,
            "train_bce": float(np.mean(bces)),
            "train_pairwise_loss": float(np.mean(pair_losses)),
            "consistency_loss": float(np.mean(consistency_losses)),
            "grad_norm": float(np.mean(grad_norms)),
            "wide_accept_rate": float(np.mean(wide_rates)),
            "reward_weak_mean": float(np.mean(weak_rewards)),
            "reward_wide_mean": float(np.mean(wide_rewards)),
            "wide_operations_accepted": accepted_ops,
        }
        if val_idx is not None:
            prediction = infer(teacher, Xc[val_idx])
            vm = metrics(y[val_idx], prediction)
            row["inner_validation_ema_teacher"] = vm
            if vm["ap"] is not None and vm["ap"] > best_ap:
                best_ap, best_epoch = vm["ap"], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}
                stale = 0
            else:
                stale += 1
        history.append(row)
        log({"stage": stage, "fold": fold, **row})
        if val_idx is not None and epoch >= 4 and stale >= PATIENCE:
            log({"stage": "early_stop", "fold": fold, "epoch": epoch,
                 "best_epoch": best_epoch, "best_inner_ap": best_ap})
            break

    if val_idx is not None:
        if best_state is None:
            raise RuntimeError("inner split did not select an EMA checkpoint")
        teacher.load_state_dict(best_state)
        torch.save(best_state, MODELS / f"fold{fold}_inner_best_ema.pt")
        ret = {"best_epoch": best_epoch, "best_inner_ap": float(best_ap), "history": history}
    else:
        path = MODELS / f"fold{fold}_outer_train_ema_epoch{epochs}.pt"
        torch.save(teacher.state_dict(), path)
        ret = {"final_epoch": epochs, "weights": str(path), "history": history}
    del student, opt, sched
    torch.cuda.empty_cache()
    return teacher, ret


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    H.set_crop(64, 96)
    H.set_margin(0)
    Xg, y, ids = H.load_dataset()
    Xc, yc, idc = palette.load_color_views()
    y, ids = y.astype(np.uint8), ids.astype(str)
    if not np.array_equal(y, yc.astype(np.uint8)) or not np.array_equal(ids, idc.astype(str)):
        raise RuntimeError("gray/color alignment mismatch")
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    fold_ids = np.full(len(y), 255, dtype=np.uint8)
    for fold, images in foldmap.items():
        fold_ids[np.isin(ids, images)] = int(fold)
    if np.any(fold_ids == 255):
        raise RuntimeError("unassigned panel rows")
    domains, group_names = load_domains(ids)
    # Keep the existing augmentation as the weak safe branch. DCAug's wider
    # branch adds one sampled, stronger transformation and must pass the reward.
    palette.H.AUG_EXTRA = ""

    base = np.load(RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz", allow_pickle=False)
    ref = np.load(RESULTS / "pv_size_conditional_rank_oof_features.npz", allow_pickle=False)
    oof_idx = np.concatenate([np.flatnonzero(np.isin(ids, foldmap[str(f)])) for f in FOLDS])
    if not np.array_equal(y[oof_idx], base["y"].astype(np.uint8)) or not np.array_equal(ids[oof_idx], ref["ids"].astype(str)):
        raise RuntimeError("OOF row alignment failed")
    posmap = {int(row): j for j, row in enumerate(oof_idx)}
    ycv = base["y"].astype(np.uint8)
    foldcv = ref["fold_ids"].astype(np.uint8)
    incumbent = base["incumbent_rank"].astype(np.float64)
    guard = base["claude_rank"].astype(np.float64)
    score = np.full(len(oof_idx), np.nan, dtype=np.float32)
    outcomes = []

    for fold in FOLDS:
        outer_train = np.flatnonzero(fold_ids != fold)
        outer_val = np.flatnonzero(fold_ids == fold)
        inner_fold = INNER_FOLD[fold]
        inner_val = outer_train[fold_ids[outer_train] == inner_fold]
        inner_train = np.setdiff1d(outer_train, inner_val, assume_unique=True)
        if not len(inner_val) or not y[inner_val].sum() or not y[inner_train].sum():
            raise RuntimeError(f"invalid nested split for outer fold {fold}")
        log({"stage": "split", "fold": fold, "inner_fold": inner_fold,
             "inner_train_n": len(inner_train), "inner_train_pos": int(y[inner_train].sum()),
             "inner_val_n": len(inner_val), "inner_val_pos": int(y[inner_val].sum()),
             "outer_n": len(outer_val), "outer_pos": int(y[outer_val].sum())})
        inner_model, selection = fit(fold, "inner", inner_train, y, domains, ids,
                                     Xg, Xc, MAX_EPOCHS, inner_val)
        selected_epoch = selection["best_epoch"]
        del inner_model
        torch.cuda.empty_cache()
        outer_model, final = fit(fold, "outer_train", outer_train, y, domains, ids,
                                 Xg, Xc, selected_epoch, None)
        prediction = infer(outer_model, Xc[outer_val])
        score[np.asarray([posmap[int(i)] for i in outer_val])] = prediction
        outer_metrics = metrics(y[outer_val], prediction)
        outcomes.append({"fold": fold, "inner_fold": inner_fold,
                         "selected_epoch": selected_epoch,
                         "inner_best_ap": selection["best_inner_ap"],
                         "inner_history": selection["history"],
                         "outer_train_history": final["history"],
                         "outer_metrics_ema_teacher": outer_metrics})
        log({"stage": "outer_complete", "fold": fold, "selected_epoch": selected_epoch,
             "inner_best_ap": selection["best_inner_ap"], "outer_metrics": outer_metrics})
        del outer_model
        torch.cuda.empty_cache()

    if np.isnan(score).any():
        raise RuntimeError("incomplete full OOF predictions")
    rank = np.empty_like(score, dtype=np.float64)
    for fold in FOLDS:
        ix = foldcv == fold
        rank[ix] = rank01(score[ix])
    candidate = quota_metrics(ycv, guard, 0.95 * incumbent + 0.05 * rank, foldcv)
    baseline = quota_metrics(ycv, guard, incumbent, foldcv)
    summary = {
        "method": "nested source-group OOF; DCAug-label reward chooses between current weak augmentation and one wider transform using student CE diversity and EMA-teacher CE consistency; same-image pairwise loss retained",
        "paper": "Domain Generalization by Rejecting Extreme Augmentations, WACV 2024",
        "arch": ARCH,
        "seed": SEED,
        "inner_fold_by_outer_fold": {str(k): int(v) for k, v in INNER_FOLD.items()},
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "pairwise_weight": PAIRWISE_WEIGHT,
        "consistency_weight": CONSISTENCY,
        "dcaug_lambda": DC_AUG_LAMBDA,
        "ema_beta": EMA_BETA,
        "wide_operations": WIDE_OPS,
        "group_names": group_names,
        "folds": outcomes,
        "quota_comparison": {"candidate_blend_005": candidate, "incumbent": baseline},
        "caveat": "all three positive-bearing folds evaluated once after inner-only checkpoint selection; quota is OOF proxy, not leaderboard score",
    }
    (RESULTS / "pv_nested_group_dcaug.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS / "pv_nested_group_dcaug_scores.npz", y=ycv, fold_ids=foldcv,
                        dcaug_ema_oof=score, dcaug_rank_oof=rank,
                        blend_005_oof=0.95 * incumbent + 0.05 * rank)
    log({"stage": "complete", "quota_comparison": summary["quota_comparison"]})


if __name__ == "__main__":
    main()
