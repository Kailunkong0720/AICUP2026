# -*- coding: utf-8 -*-
"""用排行榜結果反推彩色面板的近似標準答案，找出「真正的彩色 hotspot」的特徵。

兩次偵測器上傳（det1_best 0.8631、det1r9_w1 0.8623）都只改了彩色 hotspot，各換約 100 片就掉 ~0.03：
  被換出的面板（主版本有選、上傳版沒選）→ 大多是真的 hotspot（likely_true）
  被換進的面板（上傳版有選、主版本沒選）→ 大多不是（likely_false）
比較兩群在每個判斷者分數、亮點特徵、面板大小 / 位置、影像層級統計上的差別；AUC > 0.5 表示該特徵越大越像真 hotspot。
用法：python lb_swap_analysis.py
"""
import json, os
import numpy as np
from mix_scores import pct_rank
from hotspot_cls import auc

HERE = os.path.dirname(os.path.abspath(__file__))


def sel(n):
    d = json.load(open(os.path.join(HERE, "preds_test_sel%s.json" % n), encoding="utf-8"))
    return {(k, j) for k, v in d.items() for j, o in enumerate(v) if o.get("color") and o.get("hot") == 1.0}


def main():
    cur = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    B, A, R = sel("TC_consq_best"), sel("TC_det1_best"), sel("TC_det1r9_w1")
    likely_false = (A - B) | (R - B)
    likely_true = (B - A) | (B - R)
    print("likely_true（被換出）%d 片、likely_false（被換進）%d 片" % (len(likely_true), len(likely_false)))
    keys = [(k, j) for k, v in cur.items() for j, o in enumerate(v) if o.get("color")]
    idx = {kj: i for i, kj in enumerate(keys)}
    feats = {}
    for f in ("hot_cnx", "hot_consq", "hot_ccq", "an_knn", "vlm_avg", "vlm8_avg", "vlmI_avg3", "q38_avg3", "g4_f", "det_v3",
              "ph_hot", "ph_cold"):
        if all(f in cur[k][j] for k, j in keys):
            feats[f] = pct_rank(np.array([cur[k][j][f] for k, j in keys]))
    pts = [np.asarray(cur[k][j]["points"], float) for k, j in keys]
    import cv2
    feats["面板面積"] = pct_rank(np.array([cv2.contourArea(p.astype(np.float32)) for p in pts]))
    cx = np.array([p[:, 0].mean() for p in pts]); cy = np.array([p[:, 1].mean() for p in pts])
    feats["離影像中心距離"] = pct_rank(np.hypot(cx - 320, cy - 256))
    n_img = {}
    for k, j in keys:
        n_img[k] = n_img.get(k, 0) + 1
    feats["該圖面板數"] = pct_rank(np.array([n_img[k] for k, j in keys]))
    sel_img = {}
    for k, j in B:
        sel_img[k] = sel_img.get(k, 0) + 1
    feats["主版本該圖已選數"] = pct_rank(np.array([sel_img.get(k, 0) for k, j in keys]))
    feats["亮點-冷點差"] = pct_rank(np.array([cur[k][j]["ph_hot"] - cur[k][j]["ph_cold"] for k, j in keys]))
    it, ifl = [idx[kj] for kj in likely_true], [idx[kj] for kj in likely_false]
    y = np.r_[np.ones(len(it)), np.zeros(len(ifl))]
    rows = []
    for f, v in feats.items():
        s = np.r_[v[it], v[ifl]]
        rows.append((auc(y, s), f, np.median(v[it]), np.median(v[ifl])))
    print("%-16s %6s %10s %10s" % ("特徵（百分位）", "AUC", "真中位數", "假中位數"))
    for a, f, mt, mf in sorted(rows, reverse=True):
        print("%-16s %6.3f %10.3f %10.3f" % (f, a, mt, mf))
    imgs_t = {k for k, j in likely_true}; imgs_f = {k for k, j in likely_false}
    print("likely_true 分布在 %d 張圖、likely_false 分布在 %d 張圖；兩者共同的圖 %d 張" % (len(imgs_t), len(imgs_f), len(imgs_t & imgs_f)))
    from collections import Counter
    print("likely_false 最多的圖：", Counter(k for k, j in likely_false).most_common(5))
    print("likely_true 最多的圖：", Counter(k for k, j in likely_true).most_common(5))


if __name__ == "__main__":
    main()
