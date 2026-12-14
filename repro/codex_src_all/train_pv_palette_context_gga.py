"""Train palette-aware PV hotspot classifiers without modifying the source tree.

Inputs under C:\\AICUP_太陽面板 are read-only.  All caches, checkpoints,
logs, and summaries are written below D:\\codextaiyang.

Training uses paired gray / unlabeled-test-palette-rendered views of the same
annotated training panel, color-style/contrast/scale perturbations, and a
small cross-view consistency loss.  Validation selects on held-out synthetic
pseudo-color views while reporting gray results separately.
"""
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import json, math, random, sys, time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
OUT = Path(__import__("codex_paths").CODEX)
CACHE = OUT / "cache" / "pv_color_panel_context_m30_v1.npz"
RESULTS = OUT / "results"
MODELS = OUT / "models" / "pv_palette_context_gga"
for folder in (CACHE.parent, RESULTS, MODELS, OUT / "logs"):
    folder.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WORK))
import hotspot_cls as H

ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
FOLDS_TO_VALIDATE = ("0", "1", "2")  # fold 3 has no positive samples
SEEDS = (23,)
EPOCHS = 12
FINAL_EPOCHS = 9  # median best epoch from the three held-out folds
BASE_BATCH = 64  # each base sample contributes one gray and one pseudo-color view
LR = 1e-4
CONSISTENCY_WEIGHT = 0.08
GGA_L_GAMMA = 1e-4  # conservative first probe; official GGA-L default is larger


def load_color_views(force=False):
    """Read derived color-view images/labels; never write inside SOURCE."""
    if CACHE.is_file() and not force:
        d = np.load(CACHE, allow_pickle=False)
        return d["X_color"], d["y"], d["ids"]

    label_dir = SOURCE / "9_16_train_set" / "train" / "IR" / "label"
    color_dir = WORK / "color_val" / "IR"
    files = sorted(label_dir.glob("*.json"))
    rows = []
    for label_path in files:
        ident = label_path.stem
        d = json.loads(label_path.read_text(encoding="utf-8"))
        shapes = [s for s in d["shapes"] if len(s.get("points", [])) >= 3]
        rows.append((ident, shapes))
    n = sum(len(shapes) for _, shapes in rows)
    H.set_crop(64, 96)
    H.set_margin(0.3)
    Xc = np.empty((n, 3, 96, 64), dtype=np.float16)
    y = np.empty(n, dtype=np.uint8)
    ids = np.empty(n, dtype="U16")
    pos = 0
    for j, (ident, shapes) in enumerate(rows, 1):
        image_path = color_dir / f"{ident}.jpg"
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing derived pseudo-color view: {image_path}")
        gray = H.read_gray(str(image_path))
        polygons = [s["points"] for s in shapes]
        med, std = H.image_stats(gray, polygons)
        for s in shapes:
            Xc[pos] = H.make_input(gray, s["points"], med, std).astype(np.float16)
            y[pos] = int(s["label"] == "hotspot")
            ids[pos] = ident
            pos += 1
        if j % 100 == 0:
            print(f"color views {j}/{len(rows)} images, {pos}/{n} panels", flush=True)
    if pos != n:
        raise RuntimeError(f"expected {n} color views, built {pos}")
    np.savez_compressed(CACHE, X_color=Xc, y=y, ids=ids)
    print(f"saved D-only cache: {CACHE} shape={Xc.shape} positives={int(y.sum())}", flush=True)
    return Xc, y, ids


def average_precision(y, s):
    y = np.asarray(y, dtype=np.int32)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(-s, kind="stable")
    ranked = y[order]
    if ranked.sum() == 0:
        return float("nan")
    precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return float((precision * ranked).sum() / ranked.sum())


def score_metrics(y, s, ids):
    y = np.asarray(y, dtype=np.int32)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(-s, kind="stable")
    tp = np.cumsum(y[order])
    f1 = 2 * tp / np.maximum(np.arange(1, len(tp) + 1) + y.sum(), 1)
    cap_scores = []
    for cap in (1, 2):
        adjusted = s.copy()
        for ident in np.unique(ids):
            ix = np.flatnonzero(ids == ident)
            if len(ix) > cap:
                adjusted[ix[np.argsort(-s[ix], kind="stable")[cap:]]] = -np.inf
        ix = np.argsort(-adjusted, kind="stable")
        tp_cap = np.cumsum(y[ix])
        f1_cap = 2 * tp_cap / np.maximum(np.arange(1, len(tp_cap) + 1) + y.sum(), 1)
        cap_scores.append(float(f1_cap.max()) if len(f1_cap) else 0.0)
    return {
        "auc": float(H.auc(y, s)),
        "ap": average_precision(y, s),
        "f1_best": float(f1.max()) if len(f1) else 0.0,
        "f1_top250": float(f1[min(249, len(f1)-1)]) if len(f1) else 0.0,
        "f1_cap1": cap_scores[0],
        "f1_cap2": cap_scores[1],
        "n": int(len(y)),
        "positives": int(y.sum()),
    }


def pct_rank(x):
    x = np.asarray(x)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def augment_view(x):
    """Domain randomization for palette, contrast, viewing distance and crop jitter."""
    x = H.augment(x.astype(np.float32, copy=False))
    # Color-map luminance and camera auto-range alter within-panel contrast.
    if random.random() < 0.80:
        gamma = random.uniform(0.65, 1.55)
        raw = np.clip(x[2], 0.0, 1.0)
        mapped = np.power(raw, gamma)
        x[2] = mapped
        center = float(np.median(mapped))
        local = mapped - center
        x[1] = local / (np.abs(local).max() + 1e-3)
    if random.random() < 0.35:
        # Sensor noise is strongest in normalized intensity/contrast channels.
        x[0] += np.random.normal(0, random.uniform(0.005, 0.04), x[0].shape).astype(np.float32)
        x[1] += np.random.normal(0, random.uniform(0.005, 0.03), x[1].shape).astype(np.float32)
    return np.clip(x, -3.0, 3.0).astype(np.float32, copy=False)


def model_predict(model, X, batch=384):
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(X), batch):
            xb = torch.from_numpy(np.asarray(X[start:start+batch], dtype=np.float32)).to("cuda")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).squeeze(1)
            output.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(output) if output else np.zeros(0)


def train_fold(fold, seed, Xg, Xc, y, ids, foldmap):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    val = np.isin(ids, foldmap[fold])
    tr = ~val
    train_idx = np.flatnonzero(tr)
    val_idx = np.flatnonzero(val)
    pos = train_idx[y[train_idx] == 1]
    neg = train_idx[y[train_idx] == 0]
    if not len(pos) or not len(neg) or int(y[val].sum()) == 0:
        raise RuntimeError(f"invalid fold {fold}: train+={len(pos)} val+={int(y[val].sum())}")

    H.AUG_EXTRA = "blur,shift,contrast,zoom,sharp"
    model = H.build_model(ARCH).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=LR * 0.3, weight_decay=0.01)
    steps = math.ceil(len(train_idx) / BASE_BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * steps)
    pos_w = torch.tensor([len(neg) / max(len(pos), 1) / 4.0], device="cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    weights = np.where(y[train_idx] == 1, 8.0, 1.0).astype(np.float64)
    weights /= weights.sum()
    best_ap = -1.0
    best_state = None
    history = []
    print(f"fold={fold} seed={seed} train={len(train_idx)} (+{len(pos)}) val={len(val_idx)} (+{int(y[val].sum())})", flush=True)

    for epoch in range(EPOCHS):
        model.train()
        chosen = np.random.choice(train_idx, size=len(train_idx), replace=True, p=weights)
        total = 0.0
        grad_cosines = []; noise_alphas = []
        for start in range(0, len(chosen), BASE_BATCH):
            ix = chosen[start:start+BASE_BATCH]
            xg = np.stack([augment_view(Xg[i]) for i in ix])
            xc = np.stack([augment_view(Xc[i]) for i in ix])
            xb = torch.from_numpy(np.concatenate([xg, xc])).to("cuda")
            yb0 = torch.from_numpy(y[ix].astype(np.float32)).to("cuda")
            yb = torch.cat([yb0, yb0])
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).squeeze(1).float()
            lg, lc = logits[:len(ix)], logits[len(ix):]
            loss_g = loss_fn(lg, yb0)
            loss_c = loss_fn(lc, yb0)
            params = tuple(model.parameters())
            grads_g = torch.autograd.grad(loss_g, params, retain_graph=True)
            grads_c = torch.autograd.grad(loss_c, params, retain_graph=True)
            dot = torch.zeros((), device="cuda", dtype=torch.float32)
            norm_g = torch.zeros_like(dot); norm_c = torch.zeros_like(dot)
            for gg, gc in zip(grads_g, grads_c):
                gg = gg.float(); gc = gc.float()
                dot += torch.sum(gg * gc); norm_g += torch.sum(gg * gg); norm_c += torch.sum(gc * gc)
            grad_cos = torch.clamp(dot / (torch.sqrt(norm_g * norm_c) + 1e-12), -1.0, 1.0)
            noise_alpha = GGA_L_GAMMA * (1.0 - grad_cos)
            consistency = F.smooth_l1_loss(torch.sigmoid(lg), torch.sigmoid(lc))
            loss = 0.5 * (loss_g + loss_c) + CONSISTENCY_WEIGHT * consistency
            grad_cosines.append(float(grad_cos.detach()))
            noise_alphas.append(float(noise_alpha.detach()))
            loss.backward()
            with torch.no_grad():
                for p in params:
                    if p.grad is not None:
                        p.grad.add_(torch.randn_like(p.grad) * noise_alpha)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(ix)

        pred_color = model_predict(model, Xc[val_idx])
        pred_gray = model_predict(model, Xg[val_idx])
        mc = score_metrics(y[val_idx], pred_color, ids[val_idx])
        mg = score_metrics(y[val_idx], pred_gray, ids[val_idx])
        row = {"epoch": epoch + 1, "loss": total / len(chosen), "mean_domain_grad_cos": float(np.mean(grad_cosines)), "mean_noise_alpha": float(np.mean(noise_alphas)), "pseudo_color": mc, "gray": mg}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if mc["ap"] > best_ap:
            best_ap = mc["ap"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    stem = f"pv_palette_context_gga_f{fold}_s{seed}"
    torch.save(best_state, MODELS / f"{stem}_bestap.pt")
    model.load_state_dict(best_state)
    pred_color = model_predict(model, Xc[val_idx])
    pred_gray = model_predict(model, Xg[val_idx])
    baseline_all_scores = []
    result = {
        "fold": fold, "seed": seed,
        "best_epoch": int(max(history, key=lambda r: r["pseudo_color"]["ap"])["epoch"]),
        "history": history,
        "pseudo_color": score_metrics(y[val_idx], pred_color, ids[val_idx]),
        "gray": score_metrics(y[val_idx], pred_gray, ids[val_idx]),
        "baseline_color": {},
    }
    # Compare with the established Claude classifiers on the same held-out
    # synthetic-palette inputs. The ensemble is rank-normalized per fold.
    for tag in ("sw_lr1aug", "sw_cslr1", "sw_lr1augc", "sw_lr1augz", "sw_lr1augs"):
        preds = []
        names = []
        for s in (0, 1):
            name = f"of{fold}_{tag}_s{s}"
            weight = WORK / "runs" / f"hotspot_cls_{name}.pt"
            if not weight.is_file():
                continue
            H.set_crop(64, 96); H.set_margin(0)
            baseline = H.load_classifier(name)
            baseline_scores = model_predict(baseline, Xc[val_idx])
            preds.append(baseline_scores)
            baseline_all_scores.append(baseline_scores)
            names.append(name)
            del baseline
            torch.cuda.empty_cache()
        if preds:
            combined = np.mean([pct_rank(p) for p in preds], axis=0)
            result["baseline_color"][tag] = {"models": names, **score_metrics(y[val_idx], combined, ids[val_idx])}

    baseline_rank = np.mean([pct_rank(p) for p in baseline_all_scores], axis=0)
    result["claude_baseline_combined"] = score_metrics(y[val_idx], baseline_rank, ids[val_idx])
    np.savez_compressed(RESULTS / f"{stem}_oof_scores.npz", y=y[val_idx].astype(np.uint8), ids=ids[val_idx].astype("U16"), context_score=pred_color.astype(np.float32), claude_score=baseline_rank.astype(np.float32))
    with open(RESULTS / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    del model
    torch.cuda.empty_cache()
    return result


def run_cache():
    Xc, yc, idc = load_color_views()
    print(json.dumps({"cache": str(CACHE), "shape": list(Xc.shape), "positives": int(yc.sum()), "groups": len(np.unique(idc))}, ensure_ascii=False), flush=True)


def run_cv():
    H.set_crop(64, 96)
    H.set_margin(0.3)
    Xg, y, ids = H.load_dataset()
    Xc, yc, idc = load_color_views()
    if not np.array_equal(y.astype(np.uint8), yc) or not np.array_equal(ids.astype(str), idc.astype(str)):
        raise RuntimeError("gray/color derived views do not align exactly; stop before training")
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    rows = []
    for fold in FOLDS_TO_VALIDATE:
        for seed in SEEDS:
            rows.append(train_fold(fold, seed, Xg, Xc, y, ids, foldmap))
    summary = {
        "method": "GGA-L gradient-alignment noise on paired gray/pseudo-color domains + existing cross-view consistency; 30% panel-context margin",
        "palette_source": "unlabeled test pseudo-color palette; synthetic training views only",
        "arch": ARCH, "epochs": EPOCHS, "lr": LR, "batch_per_view": BASE_BATCH, "panel_margin": 0.3,
        "consistency_weight": CONSISTENCY_WEIGHT, "gga_l_gamma": GGA_L_GAMMA, "seeds": list(SEEDS),
        "validation": "group folds 0/1/2; select by held-out synthetic pseudo-color AP; fold 3 has zero positive hotspots",
        "folds": rows,
    }
    with open(RESULTS / "pv_palette_context_gga_cv.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    for domain in ("pseudo_color", "gray"):
        vals = [r[domain] for r in rows]
        print(f"mean {domain}: " + json.dumps({k: round(float(np.mean([v[k] for v in vals])), 5) for k in ("auc", "ap", "f1_best", "f1_top250", "f1_cap1", "f1_cap2")}, ensure_ascii=False), flush=True)
    for tag in ("sw_lr1aug", "sw_lr1augc", "sw_lr1augz", "sw_lr1augs"):
        vals = [r["baseline_color"][tag] for r in rows if tag in r["baseline_color"]]
        if vals:
            print(f"mean Claude {tag} color: " + json.dumps({k: round(float(np.mean([v[k] for v in vals])), 5) for k in ("auc", "ap", "f1_best", "f1_top250", "f1_cap1", "f1_cap2")}, ensure_ascii=False), flush=True)
    print(f"summary -> {RESULTS / 'pv_palette_dg_cv.json'}", flush=True)


def run_final():
    """Train full-data seeds after CV; checkpoints stay under D:."""
    H.set_crop(64, 96)
    H.set_margin(0.3)
    Xg, y, ids = H.load_dataset()
    Xc, yc, idc = load_color_views()
    if not np.array_equal(y.astype(np.uint8), yc) or not np.array_equal(ids.astype(str), idc.astype(str)):
        raise RuntimeError("gray/color derived views do not align exactly; stop before final training")
    H.AUG_EXTRA = "blur,shift,contrast,zoom,sharp"
    rows = []
    all_idx = np.arange(len(y))
    pos = all_idx[y == 1]; neg = all_idx[y == 0]
    weights = np.where(y == 1, 8.0, 1.0).astype(np.float64); weights /= weights.sum()
    pos_w = torch.tensor([len(neg) / max(len(pos), 1) / 4.0], device="cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    for seed in (23, 47, 71):
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed); np.random.seed(seed)
        model = H.build_model(ARCH).to("cuda")
        opt = torch.optim.AdamW(model.parameters(), lr=LR * 0.3, weight_decay=0.01)
        steps = math.ceil(len(all_idx) / BASE_BATCH)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=FINAL_EPOCHS * steps)
        history = []
        print(f"final seed={seed} train={len(all_idx)} positives={len(pos)}", flush=True)
        for epoch in range(FINAL_EPOCHS):
            model.train(); chosen = np.random.choice(all_idx, size=len(all_idx), replace=True, p=weights); total=0.0
            for start in range(0, len(chosen), BASE_BATCH):
                ix = chosen[start:start+BASE_BATCH]
                xg = np.stack([augment_view(Xg[i]) for i in ix])
                xc = np.stack([augment_view(Xc[i]) for i in ix])
                xb = torch.from_numpy(np.concatenate([xg, xc])).to("cuda")
                yb0 = torch.from_numpy(y[ix].astype(np.float32)).to("cuda")
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(xb).squeeze(1).float()
                lg, lc = logits[:len(ix)], logits[len(ix):]
                loss = 0.5*(loss_fn(lg, yb0)+loss_fn(lc, yb0)) + CONSISTENCY_WEIGHT*F.smooth_l1_loss(torch.sigmoid(lg),torch.sigmoid(lc))
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2.0); opt.step(); sched.step()
                total += float(loss.detach())*len(ix)
            row={"epoch":epoch+1,"loss":total/len(chosen)}; history.append(row); print(json.dumps(row),flush=True)
        stem=f"pv_palette_context_gga_all_s{seed}"
        out=MODELS/f"{stem}.pt"; torch.save(model.state_dict(),out)
        rows.append({"seed":seed,"weights":str(out),"history":history})
        del model; torch.cuda.empty_cache()
    with open(RESULTS/"pv_palette_dg_final_training.json","w",encoding="utf-8") as f:
        json.dump({"arch":ARCH,"epochs":FINAL_EPOCHS,"seeds":rows,"source_read_only":str(SOURCE)},f,ensure_ascii=False,indent=2)
    print("saved final model ensemble:",json.dumps(rows,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "cv"
    if mode == "cache":
        run_cache()
    elif mode == "cv":
        run_cv()
    elif mode == "final":
        run_final()
    else:
        raise SystemExit("usage: train_pv_palette_context_gga.py cache|cv|final")

