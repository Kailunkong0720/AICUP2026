# -*- coding: utf-8 -*-
"""fork（11/27 晚）：色階反推相對溫差 dt 的「刻度 / 基準」變體，在有標註的灰階訓練集上離線比較（只用 CPU）。
動機（文獻）：
  - 自動增益（AGC）把 [Tmin, Tmax] 映到 0–255；dt_peak 假設 c = Tn − Tmin 固定 → ΔT ∝ (G − Gn) / (Gn − G0)。
    G0 = 非黑像素 1% 很容易被「單一冷物體」（陰影、天空反射、框架）決定；背景參考校正（arXiv 2609.12521，以場景背景為參考）
    與 IEC TS 62446-3「同條件參考模組」的精神 → 試更穩的冷端參考：面板之間的縫 / 框架（面板多邊形外的非黑像素）中位數、5% 分位。
  - 穩健 z（median / MAD，多篇 PV 熱像文獻的同圖離群檢定）、排除熱面板後的正常面板基準。
變體（每片面板，p98 = 面板內 98% 亮度；Gn = 同圖面板中位亮度的中位數）：
  base     (p98 − Gn) / max(Gn − G0, 5)，G0 = 非黑 1%（= 現行 dt_peak）
  g5       G0 改非黑 5%
  gap      G0 改「面板外非黑像素（縫 / 框）」中位數
  gapq     G0 改面板外非黑像素 25% 分位
  rz       (p98 − Gn) / (1.4826·MAD(面板中位亮度) + 1)
  gnlow    Gn 改「面板中位亮度最低 75%」的中位數（排除熱面板拉高基準）
  rng      (p98 − Gn) / max(G99.5 − G0, 5)（假設刻度 = 整張圖動態範圍）
評估：gray_val 三場地（fold 0 = G02/G10/G06 密集、fold 1 = G04 近拍、fold 2 = G01/G03/G09/G08），dt 單獨的 AUC / AP / 最佳 F1。
用法：python fork_dt_variants.py
"""
import json, os
import numpy as np
import cv2
import hotspot_cls as H
import gray_val as GV

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["base", "g5", "gap", "gapq", "rz", "gnlow", "rng"]


def feats_for_dataset(ids):
    out = np.zeros((len(ids), len(NAMES)), np.float32)
    for i in np.unique(ids):
        idx = np.where(ids == i)[0]
        d = json.load(open(os.path.join(H.SRC, "label", i + ".json"), encoding="utf-8"))
        shapes = [s for s in d["shapes"] if len(s["points"]) >= 3]
        assert len(shapes) == len(idx), i
        img = cv2.imdecode(np.fromfile(os.path.join(H.SRC, "image", i + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
        G = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        nb = img.astype(np.int32).sum(2) >= 30
        allm = np.zeros(G.shape, np.uint8)
        med, p98 = [], []
        for s in shapes:
            m = np.zeros(G.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(s["points"])).astype(np.int32)], 1)
            allm |= m
            v = G[m.astype(bool)]
            med.append(np.median(v) if v.size else np.nan); p98.append(np.percentile(v, 98) if v.size else np.nan)
        med, p98 = np.array(med), np.array(p98)
        gv = G[nb]
        g0 = float(np.percentile(gv, 1)) if gv.size else 0.0
        g5 = float(np.percentile(gv, 5)) if gv.size else 0.0
        g995 = float(np.percentile(gv, 99.5)) if gv.size else 255.0
        out_px = G[nb & (cv2.dilate(allm, np.ones((3, 3), np.uint8)) == 0)]
        ggap = float(np.median(out_px)) if out_px.size > 50 else g0
        ggapq = float(np.percentile(out_px, 25)) if out_px.size > 50 else g0
        gn = float(np.nanmedian(med))
        lo = med[med <= np.nanpercentile(med, 75)]
        gnl = float(np.nanmedian(lo)) if lo.size else gn
        mad = float(np.nanmedian(np.abs(med - gn)))
        f = np.stack([(p98 - gn) / max(gn - g0, 5.0), (p98 - gn) / max(gn - g5, 5.0), (p98 - gn) / max(gn - ggap, 5.0),
                      (p98 - gn) / max(gn - ggapq, 5.0), (p98 - gn) / (1.4826 * mad + 1.0), (p98 - gnl) / max(gnl - g0, 5.0),
                      (p98 - gn) / max(g995 - g0, 5.0)], 1)
        out[idx] = np.nan_to_num(f, nan=-9)
    return out


def metr(y, s, img):
    o = np.argsort(-s); prec = np.cumsum(y[o]) / np.arange(1, len(o) + 1)
    ap = float((prec * y[o]).sum() / y.sum())
    return H.auc(y, s), ap, GV.best_f1(y, s)[0], GV.best_f1(y, GV.capped(s, img, 1))[0]


def main():
    H.set_crop(64, 96); H.set_margin(0)
    X, y, ids = H.load_dataset()
    F = feats_for_dataset(ids)
    np.savez(os.path.join(HERE, "fork_dt_variants_train.npz"), F=F, y=y, ids=ids)
    folds = json.load(open(os.path.join(HERE, "folds.json")))
    print("%-7s %-4s %6s %6s %6s %6s" % ("變體", "fold", "AUC", "AP", "F1", "≤1"))
    acc = {}
    for k in GV.FOLDS:
        mask = np.isin(ids, folds[k])
        if y[mask].sum() == 0:
            continue
        for c, nm in enumerate(NAMES):
            r = metr(y[mask], F[mask, c], ids[mask]); acc.setdefault(nm, []).append(r)
            print("%-7s %-4s %6.3f %6.3f %6.3f %6.3f" % ((nm, k) + r), flush=True)
    for nm in NAMES:
        v = np.array(acc[nm]); print("%-7s 平均 %6.3f %6.3f %6.3f %6.3f" % ((nm,) + tuple(v.mean(0))))


if __name__ == "__main__":
    main()
