# -*- coding: utf-8 -*-
"""二極體型 hotspot 的外觀特徵（10/24，為文字分數做準備）。

旁路二極體導通 → 一個電池串（面板短邊的 1/3 寬、整條長邊）均勻發熱。切圖（hotspot_cls 64×96，長邊垂直）：
  把寬度分成 3 條帶，各帶的平均溫度（原始灰階通道）→
  strip = (最熱帶 − 其他兩帶平均) / 面板內標準差；
  uni   = 沿長邊每一列中「最熱帶仍是同一條」的比例（整條都熱 → 接近 1；局部熱點 → 低）
  diode = strip × uni
訓練集 hotspot 分類（root_cause_category）：二極體 38、隱裂 194、破裂 212 → 看 AUC 與高分區的精確度。
用法：python diode_feat.py
"""
import json, glob, os
import numpy as np
import hotspot_cls as H
from official_metric import root_cause_category

HERE = os.path.dirname(os.path.abspath(__file__))


def feats(crop):
    g = crop[2].astype(np.float64)               # 原始灰階 0～1，(96, 64)
    bands = np.array_split(np.arange(g.shape[1]), 3)
    prof = np.stack([g[:, b].mean(1) for b in bands], 1)   # (96, 3)
    means = prof.mean(0)
    k = int(np.argmax(means))
    strip = (means[k] - np.delete(means, k).mean()) / (g.std() + 1e-6)
    uni = float((prof.argmax(1) == k).mean())
    return strip, uni, strip * uni


def main():
    X, y, ids = H.load_dataset()
    # 訓練集 hotspot 的成因類別（按 label 檔順序，與 load_dataset 相同的過濾）
    cats = []
    for f in sorted(glob.glob(os.path.join(H.SRC, "label", "*.json"))):
        for s in json.load(open(f, encoding="utf-8"))["shapes"]:
            if len(s["points"]) >= 3:
                cats.append(root_cause_category(s["label"], s.get("reason", "")) if s["label"] == "hotspot" else None)
    cats = np.array(cats, dtype=object)
    assert len(cats) == len(y)
    hs = np.where(y == 1)[0]
    F = np.array([feats(X[i]) for i in hs])
    isd = np.array([cats[i] == "hot_diode" for i in hs])
    for n, name in enumerate(("strip", "uni", "diode")):
        print("%-6s 二極體 vs 其他 hotspot AUC %.3f" % (name, H.auc(isd.astype(int), F[:, n])))
    s = F[:, 2]; o = np.argsort(-s)
    for top in (10, 20, 30, 40, 60):
        print("diode 分數前 %2d 名：二極體 %d（精確度 %.2f）" % (top, isd[o[:top]].sum(), isd[o[:top]].mean()))
    thr = np.sort(s[isd])[len(s[isd]) // 4]
    print("門檻（二極體第 25 百分位）%.3f：以上的 hotspot %d 片，其中二極體 %d" % (thr, (s >= thr).sum(), isd[s >= thr].sum()))


if __name__ == "__main__":
    main()
