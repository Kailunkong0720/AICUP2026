# -*- coding: utf-8 -*-
"""灰階 hotspot：色階反推相對溫差（dt_peak）vs 現行 gbest8 分類器，三場地留一驗證（11/27）。
彩色 HDTA 系列證實 dt_peak 有效（Public 0.8915609 → 0.8932139）；灰階有訓練標註，可以先離線驗證。
dt_peak = (面板 98% 亮度 − 同圖面板中位亮度的中位數) / (同圖正常面板亮度 − 同圖非黑像素 1% 亮度)，不用訓練。
場地同 gray_val.py（fold 0 = G02/G10/G06 遠拍密集、fold 1 = G04 近拍、fold 2 = G01/G03/G09/G08）；gbest8 用各 fold 的 OOF 模型。
指標同 gray_val：AUC、AP、最佳 F1、每圖 ≤1、≤2；另印 gbest8 與 dt 的排名平均（w = dt 的權重）。
用法：python dt_gray_val.py
"""
import json, os, sys
import numpy as np
import cv2
import hotspot_cls as H
import gray_val as GV
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__))
TAGS = ["sw_lr1aug_s0", "sw_lr1aug_s1", "sw_cslr1_s0", "sw_cslr1_s1"]   # = dino3_gray.py 的 gbest8 驗證版


def dt_for_dataset(ids):
    """依 load_dataset 的面板順序算 dt_peak（同一張圖的面板連續排列）。"""
    out = np.zeros(len(ids), np.float32)
    src = os.path.join(H.SRC)
    for i in np.unique(ids):
        idx = np.where(ids == i)[0]
        d = json.load(open(os.path.join(src, "label", i + ".json"), encoding="utf-8"))
        shapes = [s for s in d["shapes"] if len(s["points"]) >= 3]
        assert len(shapes) == len(idx), i
        img = cv2.imdecode(np.fromfile(os.path.join(src, "image", i + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
        G = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); nb = img.astype(np.int32).sum(2) >= 30
        g0 = float(np.percentile(G[nb], 1)) if nb.any() else 0.0
        med, p98 = [], []
        for s in shapes:
            m = np.zeros(G.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(s["points"])).astype(np.int32)], 1)
            v = G[m.astype(bool)]
            med.append(np.median(v) if v.size else np.nan); p98.append(np.percentile(v, 98) if v.size else np.nan)
        med, p98 = np.array(med), np.array(p98); gn = np.nanmedian(med); den = max(gn - g0, 5.0)
        out[idx] = np.nan_to_num((p98 - gn) / den, nan=-9)
    return out


def metr(y, s, img):
    o = np.argsort(-s); prec = np.cumsum(y[o]) / np.arange(1, len(o) + 1)
    ap = float((prec * y[o]).sum() / y.sum())
    return H.auc(y, s), ap, GV.best_f1(y, s)[0], GV.best_f1(y, GV.capped(s, img, 1))[0], GV.best_f1(y, GV.capped(s, img, 2))[0]


def main():
    H.set_crop(64, 96); H.set_margin(0)
    X, y, ids = H.load_dataset()
    dt = dt_for_dataset(ids)
    folds = json.load(open(os.path.join(HERE, "folds.json")))
    print("%-12s %-4s %6s %6s %6s %6s %6s" % ("設定", "fold", "AUC", "AP", "F1", "≤1", "≤2"))
    acc = {}
    for k in GV.FOLDS:
        mask = np.isin(ids, folds[k])
        if y[mask].sum() == 0:
            continue
        pg = GV.scores(TAGS, k, X, mask)
        for nm, s in [("gbest8", pg), ("dt", dt[mask])] + [("avg_w%.2f" % w, (1 - w) * pct_rank(pg) + w * pct_rank(dt[mask])) for w in (0.25, 0.5)]:
            r = metr(y[mask], s, ids[mask]); acc.setdefault(nm, []).append(r)
            print("%-12s %-4s %6.3f %6.3f %6.3f %6.3f %6.3f" % ((nm, k) + r), flush=True)
    for nm, v in acc.items():
        v = np.array(v); print("%-12s 平均 %6.3f %6.3f %6.3f %6.3f %6.3f" % ((nm,) + tuple(v.mean(0))))


if __name__ == "__main__":
    main()
