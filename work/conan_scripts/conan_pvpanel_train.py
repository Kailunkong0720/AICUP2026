# -*- coding: utf-8 -*-
"""conan-gpu 11/27（遠端 CONAN，RTX A6000）：PV-HSD 真實彩色面板 → palette-DG 配方的彩色 hotspot 判斷模型。
資料（本機 work/conan_pv_panels.py + conan_pv_crops.py 產生）：
  /root/conan_pv/conan_pv_crops.npz：X（N×3×96×64，hotspot_cls.make_input，灰階 = normalize_ir(真實 DJI 偽彩色)）、y、grp、val（留出群組 = Codex YOLO 同一切分）
  /root/conan_pv/conan_aicup_eval.npz：Xc（AICUP 訓練面板的測試調色盤上色視角，同 palette-DG）、y、grp、gfold（0 = G02/G10/G06、1 = G04、2 = G01/G03/G09/G08）、Xt / tkeys（彩色測試面板）
配方（= train_pdg.py 單視角版）：timm convnext_tiny.fb_in22k_ft_in1k、AdamW wd 0.01、OneCycle max lr 1e-4、batch 64、正例過採樣 8 倍、
  BCE pos_weight = 負/正/4、擾動 = hotspot_cls.augment（blur, shift, contrast, zoom, sharp）+ gamma + 雜訊（train_pdg.augment_view）。
每輪印 loss、PV-HSD 留出群組 AUC / AP（主要依據）、AICUP 上色視角三組場地 AUC / AP（參考：合成上色）。
用法：
  python conan_pvpanel_train.py split [epochs=9] [seed=0]        群組留出訓練；每輪存分數 → results/pvpanel_s<seed>_hist.json，最佳輪（PV 留出 AP）→ 測試分數
  python conan_pvpanel_train.py all epochs=E [seed=0]            全部 PV 群組訓練 E 輪 → 測試分數
輸出 results/conan_pvpanel_<split|all>_s<seed>_scores.json（{影像: {面板序號: 機率}}）
"""
import json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("CONAN_PV_RESULTS", os.path.join(BASE, "results"))
DATA = os.environ.get("CONAN_PV_DATA", "/root/conan_pv")
os.environ.setdefault("HF_HOME", "/root/conan_pv/hf_cache")
ARCH = "convnext_tiny.fb_in22k_ft_in1k"
LR, BATCH = 1e-4, 64
AUG_EXTRA = "blur,shift,contrast,zoom,sharp"


# ---------- 擾動（= hotspot_cls.augment + train_pdg.augment_view） ----------
def augment(x):
    import cv2
    if random.random() < 0.5:
        x = x[:, :, ::-1]
    if random.random() < 0.5:
        x = x[:, ::-1, :]
    x = x.copy()
    x[0] = x[0] * random.uniform(0.5, 1.6) + random.uniform(-0.5, 0.5)
    x[2] = np.clip(x[2], 0, 1) ** random.uniform(0.6, 1.6) * random.uniform(0.6, 1.4)
    if random.random() < 0.5:
        h, w = x.shape[1:]; s = random.uniform(0.35, 0.7)
        small = [cv2.resize(c, (max(4, int(w * s)), max(4, int(h * s))), interpolation=cv2.INTER_AREA) for c in x]
        x = np.stack([cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR) for c in small]).astype(np.float32)
    if random.random() < 0.5:
        h, w = x.shape[1:]; s = random.uniform(0.85, 1.15)
        M = np.float32([[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * h / 2]])
        x = np.stack([cv2.warpAffine(c, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for c in x]).astype(np.float32)
    if random.random() < 0.5:
        a = random.uniform(0.3, 1.0)
        for ch in (0, 2):
            x[ch] = x[ch] + a * (x[ch] - cv2.GaussianBlur(x[ch], (0, 0), 1.0))
    if random.random() < 0.5:
        h, w = x.shape[1:]
        x = np.roll(x, (random.randint(-h // 10, h // 10), random.randint(-w // 10, w // 10)), axis=(1, 2))
    return x


def augment_view(x):
    x = augment(x.astype(np.float32, copy=False))
    if random.random() < 0.80:
        mapped = np.power(np.clip(x[2], 0.0, 1.0), random.uniform(0.65, 1.55)); x[2] = mapped
        local = mapped - float(np.median(mapped)); x[1] = local / (np.abs(local).max() + 1e-3)
    if random.random() < 0.35:
        x[0] += np.random.normal(0, random.uniform(0.005, 0.04), x[0].shape).astype(np.float32)
        x[1] += np.random.normal(0, random.uniform(0.005, 0.03), x[1].shape).astype(np.float32)
    return np.clip(x, -3.0, 3.0).astype(np.float32, copy=False)


def auc(y, p):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(len(p)); pos = y == 1; n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def ap(y, p):
    o = np.argsort(-p); yy = y[o]; prec = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / max(yy.sum(), 1))


@torch.no_grad()
def predict(model, X, bs=1024):
    model.eval(); out = []
    for b in range(0, len(X), bs):
        x = torch.from_numpy(np.asarray(X[b:b + bs], np.float32)).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(x).float()).squeeze(1).cpu().numpy())
    return np.concatenate(out)


def to_json(tkeys, p, path):
    out = {}
    for key, s in zip(tkeys, p):
        k, j = str(key).rsplit("|", 1); out.setdefault(k, {})[j] = round(float(s), 6)
    json.dump(out, open(path, "w", encoding="utf-8"))


def main(mode, epochs, seed):
    import timm
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    z = np.load(os.path.join(DATA, "conan_pv_crops.npz")); X, y, val = z["X"], z["y"].astype(int), z["val"]
    e = np.load(os.path.join(DATA, "conan_aicup_eval.npz")); Xc, yc, gf, Xt, tkeys = e["Xc"], e["y"].astype(int), e["gfold"], e["Xt"], e["tkeys"]
    tr = np.where(~val)[0] if mode == "split" else np.arange(len(y)); va = np.where(val)[0]
    print("%s：PV 訓練 %d（hotspot %d）、PV 留出 %d（hotspot %d）；AICUP 上色視角 %d（hotspot %d）" % (
        mode, len(tr), y[tr].sum(), len(va), y[va].sum(), len(yc), yc.sum()), flush=True)
    model = timm.create_model(ARCH, pretrained=True, num_classes=1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR * 0.3, weight_decay=0.01)
    steps = epochs * math.ceil(len(tr) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)
    yt = y[tr]; wts = np.where(yt == 1, 8.0, 1.0); wts /= wts.sum()
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(yt == 0).sum() / (yt == 1).sum() / 4.0], device="cuda"))
    hist = []; best = None

    def evaluate(tag, tl):
        r = {"epoch": tag, "loss": tl}
        if mode == "split":
            p = predict(model, X[va]); r["pv_auc"], r["pv_ap"] = auc(y[va], p), ap(y[va], p)
        pc = predict(model, Xc)
        r["aicup_all"] = (auc(yc, pc), ap(yc, pc))
        for f in (0, 1, 2):
            m = gf == f; r["aicup_f%d" % f] = (auc(yc[m], pc[m]), ap(yc[m], pc[m]))
        print("第 %s 輪 loss %.4f｜PV 留出 AUC %s AP %s｜AICUP 上色 全 %.3f/%.3f、f0 %.3f/%.3f、f1 %.3f/%.3f、f2 %.3f/%.3f" % (
            tag, tl, "%.3f" % r["pv_auc"] if "pv_auc" in r else "-", "%.3f" % r["pv_ap"] if "pv_ap" in r else "-",
            *r["aicup_all"], *r["aicup_f0"], *r["aicup_f1"], *r["aicup_f2"]), flush=True)
        return r

    for ep in range(epochs):
        model.train(); chosen = np.random.choice(tr, size=len(tr), p=wts); tot = 0.0; t0 = time.time()
        for b in range(0, len(chosen), BATCH):
            ix = chosen[b:b + BATCH]
            xb = torch.from_numpy(np.stack([augment_view(np.array(X[i], np.float32)) for i in ix])).cuda()
            yb = torch.from_numpy(y[ix].astype(np.float32)).cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lo = model(xb).squeeze(1).float()
            loss = lossf(lo, yb); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
            tot += float(loss.detach()) * len(ix)
        r = evaluate(ep + 1, tot / len(chosen)); r["sec"] = time.time() - t0; hist.append(r)
        key = r.get("pv_ap", ep)
        if best is None or key > best[0]:
            best = (key, ep + 1, predict(model, Xt))
    tag = "%s_s%d" % (mode, seed)
    json.dump(hist, open(os.path.join(RES, "pvpanel_%s_hist.json" % tag), "w"), indent=1)
    if mode == "split":
        print("最佳輪（PV 留出 AP）：第 %d 輪 AP %.3f" % (best[1], best[0]), flush=True)
        to_json(tkeys, best[2], os.path.join(RES, "conan_pvpanel_%s_scores.json" % tag))
    else:
        to_json(tkeys, predict(model, Xt), os.path.join(RES, "conan_pvpanel_%s_scores.json" % tag))
        torch.save(model.state_dict(), os.path.join(DATA, "pvpanel_%s.pt" % tag))
    print("→ results/conan_pvpanel_%s_scores.json" % tag, flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1], int(o.get("epochs", 9)), int(o.get("seed", 0)))
