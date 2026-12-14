# -*- coding: utf-8 -*-
"""conan-gpu 12/01：比賽技巧離線驗證 ①「每張圖基數 / 圖層級閘門」後處理（只用 CPU，只評估、不出上傳檔）。
來源技巧：VinBigData / Severstal 的「圖層級分類器閘門」、Instacart 期望 F1 的每單基數、CIKM Cup 的每使用者 top-k。
資料：fork3_tail_eval.load()（訓練 IR 以測試色盤上色、整片面板真標籤）。基礎分數 b = f3 或 f4（等權 pct_rank）。
變體（全部事先固定，不挑參數）：
  base        b
  rel         b − 同張圖 b 的中位數（圖內相對）
  gate        ½ rank(b) + ½ rank(圖內 b 最大值)        —— 圖層級閘門（這張圖有沒有 hotspot）
  wrank       ½ rank(b) + ½ rank(−圖內名次)            —— 圖內第 1 名優先
  sel+ / sel− 尾段情境：同張圖已經有面板被 f3 前 T 選走 → b ± 0.1（基數：已選圖較可能 / 較不可能再有）
指標：AP（全部、三場地）、尾段準度（拿掉 f3 前 T 後取前 K；T 300/600/1000 × K 20/50；三場地平均）。
用法：python conan_card_eval.py
"""
import csv, os
import numpy as np
from mix_scores import pct_rank
import fork3_tail_eval as FT

HERE = os.path.dirname(os.path.abspath(__file__))


def img_ids():
    R = list(csv.DictReader(open(os.path.join(HERE, "runs", "conan_synth_pvhsd.csv"), encoding="utf-8")))
    return np.array([r["image"] for r in R])


def per_img(img, s, fn):
    out = np.empty(len(s))
    for u in np.unique(img):
        m = img == u; out[m] = fn(s[m])
    return out


def main():
    S, y, fold = FT.load(); img = img_ids(); N = len(y)
    R = {k: pct_rank(v) for k, v in S.items()}
    f3 = (R["dt"] + R["pvhsd"] + R["hsa_r0"]) / 3
    f4 = (R["dt"] + R["pvhsd"] + R["hsa_r0"] + R["pvpanel_v2"]) / 4
    print("面板 %d、hotspot %d、影像 %d；每張圖 hotspot 數分佈：%s" % (N, y.sum(), len(np.unique(img)),
          np.bincount(per_img(img, y.astype(float), lambda a: a.sum()).astype(int)[np.unique(img, return_index=True)[1]])))
    print("%-12s %-8s %6s %20s %8s %s" % ("基礎", "變體", "AP", "fold AP 0/1/2", "尾段均", "T300K20 T300K50 T600K20 T600K50 T1000K20 T1000K50"))
    for bn, b in (("f3", f3), ("f4", f4)):
        V = {"base": b,
             "rel": b - per_img(img, b, np.median),
             "gate": 0.5 * pct_rank(b) + 0.5 * pct_rank(per_img(img, b, np.max)),
             "wrank": 0.5 * pct_rank(b) + 0.5 * pct_rank(-per_img(img, b, lambda a: np.argsort(np.argsort(-a)).astype(float)))}
        for vn in list(V) + ["sel+", "sel-"]:
            s = V.get(vn, b)
            aps = [FT.ap(y[fold == f], s[fold == f]) for f in (0, 1, 2)]; tl = []
            for T in (300, 600, 1000):
                for K in (20, 50):
                    v = []
                    for f in (0, 1, 2):
                        m = np.where(fold == f)[0]; Tf = int(round(T * len(m) / N)); Kf = max(5, int(round(K * len(m) / N)))
                        ss = s[m].copy()
                        if vn in ("sel+", "sel-"):
                            chosen = m[np.argsort(-f3[m], kind="stable")[:Tf]]
                            has = np.isin(img[m], np.unique(img[chosen]))
                            ss = ss + (0.1 if vn == "sel+" else -0.1) * has
                        v.append(FT.tail(y[m], ss, f3[m], Tf, Kf))
                    tl.append(np.mean(v))
            print("%-12s %-8s %6.3f %20s %8.3f %s" % (bn, vn, FT.ap(y, s), " ".join("%.3f" % x for x in aps), np.mean(tl), " ".join("%.3f" % x for x in tl)))


if __name__ == "__main__":
    main()
