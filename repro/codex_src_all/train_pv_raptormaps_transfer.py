"""Pretrain ConvNeXt on public PV thermal modules, then test group-held-out transfer.

All downloaded data, caches, checkpoints, logs and predictions stay on D:. The
competition source tree on C: is read-only. This is a research ablation; it does
not alter a submission unless its OOF rank blend is useful.
"""
import json
import os
import random
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "raptormaps_transfer"
CACHE_DIR = ROOT / "cache" / "raptormaps"
ARCHIVE = CACHE_DIR / "2020-02-14_InfraredSolarModules.zip"
PRETRAIN_CACHE = CACHE_DIR / "raptormaps_12class_inputs_v1.npz"
PRETRAIN_CKPT = MODELS / "convnext_tiny_raptormaps_12class_best.pt"
TARGET_CKPT_DIR = MODELS / "target_folds"
OOF_OUT = RESULTS / "pv_raptormaps_transfer_oof.npz"
OOF_JSON = RESULTS / "pv_raptormaps_transfer_oof.json"
LOG = ROOT / "logs" / "pv_raptormaps_transfer.log"
ARCH_NAME = "convnext_tiny.fb_in22k_ft_in1k"
FOLDS = ("0", "1", "2")
EPOCHS_SOURCE = 8
EPOCHS_TARGET = 12
BATCH_SOURCE = 128
BATCH_TARGET = 128
TARGET_LR = 8e-5
POS_CLASSES = ("Cell", "Cell-Multi", "Hot-Spot", "Hot-Spot-Multi")

for p in (RESULTS, MODELS, TARGET_CKPT_DIR, CACHE_DIR, LOG.parent):
    p.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(WORK))
import hotspot_cls as H

H.set_crop(64, 96)
H.set_margin(0)
H.AUG_EXTRA = "blur,shift,contrast,zoom,sharp"


def log(obj):
    line = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def make_input_from_gray(gray):
    im = cv2.resize(gray, (64, 96), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    med = float(np.median(im))
    std = float(im.std()) + 1e-3
    local = im - med
    local /= float(np.abs(local).max()) + 1e-3
    z = np.clip((im - med) / std / 3.0, -3.0, 3.0)
    return np.stack([z, local, im / 255.0]).astype(np.float16)


def prepare_raptormaps(force=False):
    if PRETRAIN_CACHE.is_file() and not force:
        z = np.load(PRETRAIN_CACHE, allow_pickle=False)
        return z["X"], z["y"], [str(v) for v in z["classes"]]
    if not ARCHIVE.is_file():
        raise FileNotFoundError(f"Download the official dataset archive to {ARCHIVE}")
    with zipfile.ZipFile(ARCHIVE) as zf:
        meta_path = "InfraredSolarModules/module_metadata.json"
        meta = json.loads(zf.read(meta_path))
        classes = sorted({v["anomaly_class"] for v in meta.values()})
        class_id = {name: i for i, name in enumerate(classes)}
        rows = list(meta.values())
        X = np.empty((len(rows), 3, 96, 64), dtype=np.float16)
        y = np.empty(len(rows), dtype=np.uint8)
        for j, row in enumerate(rows):
            member = "InfraredSolarModules/" + row["image_filepath"]
            buf = np.frombuffer(zf.read(member), dtype=np.uint8)
            gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise RuntimeError(f"failed to decode {member}")
            X[j] = make_input_from_gray(gray)
            y[j] = class_id[row["anomaly_class"]]
            if j and j % 5000 == 0:
                log({"stage": "prepare", "rows": j, "total": len(rows)})
    np.savez_compressed(PRETRAIN_CACHE, X=X, y=y, classes=np.asarray(classes, dtype="U32"))
    summary = {"stage": "prepared", "n": len(y), "shape": list(X.shape),
               "classes": {c: int((y == class_id[c]).sum()) for c in classes},
               "cache": str(PRETRAIN_CACHE), "archive_sha256": __import__("hashlib").sha256(ARCHIVE.read_bytes()).hexdigest()}
    log(summary)
    return X, y, classes


def model_12(pretrained):
    if pretrained:
        m = H.build_model("timm:" + ARCH_NAME)
        m.head.fc = torch.nn.Linear(m.head.fc.in_features, 12)
    else:
        import timm
        m = timm.create_model(ARCH_NAME, pretrained=False, num_classes=12)
    return m


def class_split(y, seed=2026, val_frac=0.12):
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in np.unique(y):
        ix = np.flatnonzero(y == c)
        rng.shuffle(ix)
        nval = max(1, round(len(ix) * val_frac))
        va.extend(ix[:nval]); tr.extend(ix[nval:])
    return np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64)


def source_gpu_aug(x):
    b = len(x)
    # Preserve consistency among the three handcrafted gray channels.
    raw = x[:, 2:3]
    gain = torch.empty((b, 1, 1, 1), device=x.device).uniform_(0.78, 1.22)
    bias = torch.empty((b, 1, 1, 1), device=x.device).uniform_(-0.08, 0.08)
    raw = (raw * gain + bias).clamp(0, 1)
    med = raw.flatten(1).median(dim=1).values.view(b, 1, 1, 1)
    std = raw.flatten(1).std(dim=1).view(b, 1, 1, 1) + 1e-3
    dev = raw - med
    local = dev / (dev.abs().flatten(1).amax(dim=1).view(b, 1, 1, 1) + 1e-3)
    z = (dev / std / 3.0).clamp(-3, 3)
    out = torch.cat([z, local, raw], dim=1)
    hflip = torch.rand(b, device=x.device) < 0.5
    vflip = torch.rand(b, device=x.device) < 0.5
    if hflip.any():
        out[hflip] = out[hflip].flip(-1)
    if vflip.any():
        out[vflip] = out[vflip].flip(-2)
    return out


def source_metrics(model, X, y, ix):
    model.eval()
    pred = []
    with torch.inference_mode():
        for start in range(0, len(ix), 256):
            xb = torch.from_numpy(np.asarray(X[ix[start:start+256]], dtype=np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred.append(model(xb).float().argmax(dim=1).cpu().numpy())
    p = np.concatenate(pred)
    yt = y[ix]
    recalls = [float(np.mean(p[yt == c] == c)) for c in np.unique(yt)]
    return {"accuracy": float(np.mean(p == yt)), "macro_recall": float(np.mean(recalls)),
            "per_class_recall": recalls}


def pretrain_source(X, y, classes, force=False):
    if PRETRAIN_CKPT.is_file() and not force:
        log({"stage": "source_pretrain_skipped", "checkpoint": str(PRETRAIN_CKPT)})
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    seed = 26025
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    tr, va = class_split(y, seed=seed)
    class_counts = np.bincount(y[tr], minlength=12)
    weights = (1.0 / np.sqrt(class_counts[y[tr]])).astype(np.float64)
    weights /= weights.sum()
    model = model_12(pretrained=True).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=0.02)
    steps = int(np.ceil(len(tr) / BATCH_SOURCE))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2.5e-4,
                                                    total_steps=EPOCHS_SOURCE * steps)
    rng = np.random.default_rng(seed)
    best = -1.0
    for epoch in range(EPOCHS_SOURCE):
        model.train()
        chosen = rng.choice(tr, size=len(tr), replace=True, p=weights)
        losses = []
        for start in range(0, len(chosen), BATCH_SOURCE):
            ix = chosen[start:start+BATCH_SOURCE]
            xb = torch.from_numpy(np.asarray(X[ix], dtype=np.float32)).cuda()
            yb = torch.from_numpy(y[ix].astype(np.int64)).cuda()
            xb = source_gpu_aug(xb)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = F.cross_entropy(logits.float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step(); scheduler.step()
            losses.append(float(loss.detach()))
        metrics = source_metrics(model, X, y, va)
        row = {"stage": "source_pretrain", "epoch": epoch+1, "loss": float(np.mean(losses)), **metrics}
        log(row)
        if metrics["macro_recall"] > best:
            best = metrics["macro_recall"]
            torch.save(model.state_dict(), PRETRAIN_CKPT)
    del model
    torch.cuda.empty_cache()
    log({"stage": "source_pretrain_done", "best_macro_recall": best, "checkpoint": str(PRETRAIN_CKPT),
         "classes": classes, "positive_source_classes": list(POS_CLASSES)})


def binary_logit(logits, pos_ids):
    all_ids = [i for i in range(12) if i not in pos_ids]
    return torch.logsumexp(logits[:, pos_ids].float(), dim=1) - torch.logsumexp(logits[:, all_ids].float(), dim=1)


def predict_binary(model, X, batch=384, pos_ids=(0, 1, 5, 6)):
    model.eval(); out = []
    with torch.inference_mode():
        for start in range(0, len(X), batch):
            xb = torch.from_numpy(np.asarray(X[start:start+batch], dtype=np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb)
            out.append(torch.sigmoid(binary_logit(logits, pos_ids)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def average_precision(y, s):
    order = np.argsort(-s, kind="stable")
    z = y[order]
    return float(((np.cumsum(z) / np.arange(1, len(z)+1)) * z).sum() / max(int(z.sum()), 1))


def train_target_fold(fold, seed, X, y, ids, foldmap, pos_ids):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    random.seed(seed); np.random.seed(seed)
    val = np.isin(ids, foldmap[fold])
    tr = ~val
    train_idx, val_idx = np.flatnonzero(tr), np.flatnonzero(val)
    pos = train_idx[y[train_idx] == 1]
    neg = train_idx[y[train_idx] == 0]
    model = model_12(pretrained=False).cuda()
    state = torch.load(PRETRAIN_CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.train()
    opt = torch.optim.AdamW([{"params": [p for n,p in model.named_parameters() if not n.startswith("head.fc.")], "lr": TARGET_LR * 0.3},
                             {"params": model.head.fc.parameters(), "lr": TARGET_LR}], weight_decay=0.015)
    steps = int(np.ceil(len(train_idx) / BATCH_TARGET))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[TARGET_LR*0.3, TARGET_LR],
                                                 total_steps=EPOCHS_TARGET * steps)
    pos_w = torch.tensor([len(neg) / max(len(pos), 1) / 4.0], device="cuda")
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    sample_w = np.where(y[train_idx] == 1, 8.0, 1.0).astype(np.float64)
    sample_w /= sample_w.sum()
    rng = np.random.default_rng(seed)
    best_ap, best_state, history = -1.0, None, []
    for epoch in range(EPOCHS_TARGET):
        model.train()
        chosen = rng.choice(train_idx, size=len(train_idx), replace=True, p=sample_w)
        losses = []
        for start in range(0, len(chosen), BATCH_TARGET):
            ix = chosen[start:start+BATCH_TARGET]
            xb = np.stack([H.augment(np.asarray(X[i], dtype=np.float32)) for i in ix])
            xb = torch.from_numpy(xb).cuda()
            yb = torch.from_numpy(y[ix].astype(np.float32)).cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = bce(binary_logit(logits, pos_ids), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step()
            losses.append(float(loss.detach()))
        score = predict_binary(model, X[val_idx], pos_ids=pos_ids)
        ap = average_precision(y[val_idx], score)
        row = {"stage": "target_finetune", "fold": fold, "epoch": epoch+1,
               "loss": float(np.mean(losses)), "ap": ap, "val_n": len(val_idx),
               "val_positive": int(y[val_idx].sum())}
        history.append(row); log(row)
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError(f"no target checkpoint for fold {fold}")
    ckpt = TARGET_CKPT_DIR / f"pv_raptormaps_f{fold}_bestap.pt"
    torch.save(best_state, ckpt)
    model.load_state_dict(best_state, strict=True)
    scores = predict_binary(model, X[val_idx], pos_ids=pos_ids)
    result = {"fold": fold, "n": len(val_idx), "positives": int(y[val_idx].sum()),
              "best_ap": best_ap, "best_epoch": int(np.argmax([h["ap"] for h in history]) + 1),
              "checkpoint": str(ckpt), "history": history}
    del model
    torch.cuda.empty_cache()
    return result, val_idx, scores


def select_quota(y, guard, incumbent, candidate, fold_ids, alpha):
    rate, core_share, pool_share = 900/16377, 790/900, 1400/16377
    k = max(1, round(len(y) * rate))
    core = min(k, round(k * core_share))
    pool = max(core, min(len(y), round(len(y) * pool_share)))
    order = np.argsort(-guard, kind="stable")
    avail = order[core:pool]
    combo = (1-alpha)*incumbent + alpha*candidate
    selected = np.r_[order[:core], avail[np.argsort(-combo[avail], kind="stable")[:k-core]]]
    return {"tp": int(y[selected].sum()), "quota": int(k),
            "fold_tp": [int(y[selected[fold_ids[selected] == f]].sum()) for f in range(3)],
            "f1": float(2*y[selected].sum()/(k+y.sum()))}


def finetune_cv(classes):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if not PRETRAIN_CKPT.is_file():
        raise FileNotFoundError(PRETRAIN_CKPT)
    cache = np.load(ROOT / "cache" / "pv_color_panel_views_v1.npz", allow_pickle=False)
    X = cache["X_color"]
    y = cache["y"].astype(np.uint8)
    ids = cache["ids"].astype(str)
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    pos_ids = tuple(class_to_idx[c] for c in POS_CLASSES)
    ranks = np.load(RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz", allow_pickle=False)
    rows, all_y, all_scores, all_fold_ids = [], [], [], []
    for fi, fold in enumerate(FOLDS):
        result, ix, score = train_target_fold(fold, 31800 + fi, X, y, ids, foldmap, pos_ids)
        result["group_ids"] = sorted(set(ids[ix]))[:5]
        rows.append(result)
        all_y.append(y[ix])
        all_scores.append(rank01(score))
        all_fold_ids.append(np.full(len(ix), fi, dtype=np.uint8))
    y_oof = np.concatenate(all_y)
    if not np.array_equal(y_oof, ranks["y"].astype(np.uint8)):
        raise RuntimeError("target OOF labels/order do not match incumbent rank arrays")
    model_rank = np.concatenate(all_scores)
    guard = ranks["claude_rank"].astype(np.float64)
    incumbent = ranks["incumbent_rank"].astype(np.float64)
    fold_ids = np.concatenate(all_fold_ids)
    baseline = select_quota(y_oof, guard, incumbent, incumbent, fold_ids, 0)
    blends = {str(a): select_quota(y_oof, guard, incumbent, model_rank, fold_ids, a)
              for a in (0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0)}
    out = {"method": "RaptorMaps 12-class IR ConvNeXt transfer; binary target probability sums Cell, Cell-Multi, Hot-Spot, Hot-Spot-Multi logits, then group-held-out fine-tune",
           "n": len(y_oof), "positives": int(y_oof.sum()), "positive_source_classes": list(POS_CLASSES),
           "source_checkpoint": str(PRETRAIN_CKPT), "baseline_incumbent": baseline,
           "model_blends": blends, "folds": rows,
           "limitations": "source module labels and 24x40 imagery differ from AIDEA; pooled group-held-out fixed-quota OOF is only a proxy"}
    OOF_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(OOF_OUT, y=y_oof, model_rank=model_rank, guard_rank=guard,
                        incumbent_rank=incumbent, fold_ids=fold_ids)
    log({"stage": "target_cv_done", "baseline": baseline, "blends": blends,
         "summary": str(OOF_JSON), "scores": str(OOF_OUT)})


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x)-1, 1)


def main():
    opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    mode = opts.get("mode", "all")
    force = opts.get("force", "0") == "1"
    started = time.time()
    X, y, classes = prepare_raptormaps(force=force)
    if mode in ("all", "pretrain"):
        pretrain_source(X, y, classes, force=force)
    if mode in ("all", "finetune"):
        finetune_cv(classes)
    log({"stage": "run_done", "mode": mode, "minutes": round((time.time()-started)/60, 2)})


if __name__ == "__main__":
    main()
