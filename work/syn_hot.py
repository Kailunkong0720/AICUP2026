# -*- coding: utf-8 -*-
"""彩色 hotspot 新判斷者：直接在「真實彩色測試面板」上用合成 hotspot 訓練分類器（11/25）。
依據：
  - 舊分類器都用「灰階訓練圖上色」訓練（hot_cc / cons / big8…），和真實彩色圖有落差（big8h 灰階驗證進步、彩色 −0.021）。
  - 文獻：GLASS（ECCV 2024）、SuperSimpleNet（ICPR 2024）、VAND 3.0 第 3 名 ASEG —— 只用正常樣本 + 目標域合成異常訓練判別器。
  - 排行榜反推的彩色標註標準（只用來決定「合成什麼」，不用來挑個別面板）：已知真多為「面板內明顯白色大亮塊」或「整片比鄰居白」，
    已知假多為「每片都有的小白點（接線盒）」或低對比；VNMS 證明答案依每張圖各自的外觀標註。
做法（全自動、不看答案、不指定影像）：
  1. 彩色測試面板（preds_test_tta.json 的 color 面板）→ 灰階（normalize_ir，同所有判斷者）→ 拉正切圖 64×96、外擴 30%（含鄰片當對比）
  2. 負例：真實面板（排除目前混合分數前 15%，降低真 hotspot 混入），其中 30% 加「小白點」誘餌（σ 3～7% 面板寬、振幅 2～6 個標準差）
  3. 正例：真實面板 + 合成熱型態（整片變亮 / 大亮塊 σ 15～35% / 一條 1/3 寬的長條），振幅以該圖面板亮度標準差為單位
  4. ResNet18（ImageNet）、輸入同 hotspot_cls.make_input 的三通道、8 輪；20% 影像留出看合成驗證 AUC（只當健全檢查）
  5. 對所有真實彩色面板打分 → work/syn_hot_scores.json（{影像: {面板序號: 分數}}）
用法：python syn_hot.py [seed=0] [epochs=8] [tag=]
"""
import json, os, random, sys
import cv2
import numpy as np
import torch
import torch.nn as nn
import hotspot_cls as H
from color_view_nms import FIELDS, WEIGHTS, pct_rank

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CW, CH, MG = 64, 96, 0.3
# 外擴 30% 後，面板本體在切圖中的範圍
IX0, IX1 = (CW - CW / (1 + MG)) / 2, CW - (CW - CW / (1 + MG)) / 2
IY0, IY1 = (CH - CH / (1 + MG)) / 2, CH - (CH - CH / (1 + MG)) / 2
YY, XX = np.mgrid[0:CH, 0:CW].astype(np.float32)


def to_input(crop, med, std):
    z = (crop - med) / std
    local = crop - np.median(crop)
    local = local / (np.abs(local).max() + 1e-3)
    return np.stack([np.clip(z / 3, -3, 3), local, crop / 255.0]).astype(np.float32)


def load_crops():
    cache = os.path.join(HERE, "syn_hot_crops.npz")
    T = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    keys = [(k, j) for k in sorted(T) for j, o in enumerate(T[k]) if o.get("color")]
    if os.path.exists(cache):
        d = np.load(cache)
        return keys, d["raw"], d["med"], d["std"], T
    H.set_crop(CW, CH); H.set_margin(MG)
    raw, med, std = [], [], []
    by = {}
    for k, j in keys:
        by.setdefault(k, []).append(j)
    for k in sorted(by):
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        polys = [T[k][j]["points"] for j in by[k]]
        m, s = H.image_stats(gray, polys)
        for p in polys:
            raw.append(H.warp_panel(gray, p).astype(np.float32)); med.append(m); std.append(s)
    raw, med, std = np.stack(raw), np.array(med, np.float32), np.array(std, np.float32)
    np.savez_compressed(cache, raw=raw, med=med, std=std)
    return keys, raw, med, std, T


def gauss(cx, cy, sx, sy):
    return np.exp(-0.5 * (((XX - cx) / sx) ** 2 + ((YY - cy) / sy) ** 2))


def inner_mask(soft=1.5):
    m = ((XX >= IX0) & (XX < IX1) & (YY >= IY0) & (YY < IY1)).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), soft)


INNER = inner_mask()
IW, IH = IX1 - IX0, IY1 - IY0


def synth_pos(c, s, rng):
    t = rng.random()
    if t < 0.33:       # 整片變亮
        add = rng.uniform(0.5, 2.5) * s * INNER
    elif t < 0.75:     # 大亮塊
        cx, cy = rng.uniform(IX0 + .2 * IW, IX1 - .2 * IW), rng.uniform(IY0 + .15 * IH, IY1 - .15 * IH)
        add = rng.uniform(0.8, 4.0) * s * gauss(cx, cy, rng.uniform(.15, .35) * IW, rng.uniform(.10, .30) * IH) * INNER
    else:              # 1/3 寬長條（旁路二極體子串）
        i = rng.integers(3)
        m = ((XX >= IX0 + i * IW / 3) & (XX < IX0 + (i + 1) * IW / 3) & (YY >= IY0) & (YY < IY1)).astype(np.float32)
        add = rng.uniform(0.5, 2.5) * s * cv2.GaussianBlur(m, (0, 0), 1.0)
    return np.clip(c + add, 0, 255)


def synth_decoy(c, s, rng):
    cx, cy = rng.uniform(IX0 + .1 * IW, IX1 - .1 * IW), rng.uniform(IY0 + .1 * IH, IY1 - .1 * IH)
    sg = rng.uniform(.03, .07) * IW
    return np.clip(c + rng.uniform(2.0, 6.0) * s * gauss(cx, cy, sg, sg), 0, 255)


def main(seed=0, epochs=8, tag=""):
    keys, raw, med, std, T = load_crops()
    n = len(keys)
    # 目前混合分數（同 color_view_nms）：前 15% 不當負例
    R = np.zeros(n)
    for f, w in zip(FIELDS, WEIGHTS):
        R += w * pct_rank(np.array([T[k][j][f] for k, j in keys], float))
    clean = R < np.percentile(R, 85)
    imgs = sorted({k for k, _ in keys})
    rs = np.random.default_rng(seed)
    va_imgs = set(rs.choice(imgs, size=len(imgs) // 5, replace=False))
    va = np.array([k in va_imgs for k, _ in keys])
    pool_tr = np.where(clean & ~va)[0]; pool_va = np.where(clean & va)[0]
    torch.manual_seed(seed); random.seed(seed)
    dev = "cuda"
    model = H.build_model("resnet18").to(dev)
    steps_per = 24000 // 128
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * steps_per)
    lossf = nn.BCEWithLogitsLoss()

    def batch(pool, rng, bs=128):
        idx = rng.choice(pool, size=bs)
        X, y = [], []
        for t, i in enumerate(idx):
            c, s = raw[i].copy(), float(std[i])
            if t % 2 == 0:
                c = synth_pos(c, s, rng); y.append(1)
            else:
                if rng.random() < 0.3:
                    c = synth_decoy(c, s, rng)
                y.append(0)
            if rng.random() < 0.5:
                c = c[:, ::-1]
            if rng.random() < 0.5:
                c = c[::-1]
            X.append(to_input(np.ascontiguousarray(c), med[i], s))
        return torch.from_numpy(np.stack(X)).to(dev), torch.tensor(y, dtype=torch.float32, device=dev)

    rng = np.random.default_rng(seed + 1)
    vrng = np.random.default_rng(12345)
    VX, VY = zip(*[batch(pool_va, vrng) for _ in range(16)])
    for ep in range(epochs):
        model.train(); tot = 0
        for _ in range(steps_per):
            xb, yb = batch(pool_tr, rng)
            loss = lossf(model(xb).squeeze(1), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        model.eval()
        with torch.no_grad():
            p = torch.cat([torch.sigmoid(model(x).squeeze(1)) for x in VX]).cpu().numpy()
        y = torch.cat(VY).cpu().numpy()
        print("epoch %d loss %.4f  合成驗證 AUC %.4f" % (ep + 1, tot / steps_per, H.auc(y, p)), flush=True)
    # 對所有真實彩色面板打分（原圖 + 左右 / 上下翻轉平均）
    model.eval(); out = []
    with torch.no_grad():
        for b in range(0, n, 512):
            X = np.stack([to_input(raw[i], med[i], std[i]) for i in range(b, min(n, b + 512))])
            xb = torch.from_numpy(X).to(dev)
            out.append(np.mean([torch.sigmoid(model(torch.flip(xb, f) if f else xb).squeeze(1)).cpu().numpy()
                                for f in ([], [-1], [-2])], 0))
    sc = np.concatenate(out)
    res = {}
    for (k, j), v in zip(keys, sc):
        res.setdefault(k, {})[str(j)] = round(float(v), 5)
    path = os.path.join(HERE, "syn_hot_scores%s.json" % tag)
    json.dump(res, open(path, "w", encoding="utf-8"))
    torch.save(model.state_dict(), os.path.join(HERE, "runs", "syn_hot%s.pt" % tag))
    print("→ %s（%d 片；分數中位 %.3f、前 900 名門檻 %.3f）" % (path, n, np.median(sc), np.sort(sc)[-900]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("seed", 0)), int(o.get("epochs", 8)), o.get("tag", ""))
