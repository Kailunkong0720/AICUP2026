# -*- coding: utf-8 -*-
"""灰階 hotspot：依影像面板數切換分類器（10/22）。

三場景驗證（gray_val.py 修正切圖後）：外擴 30% 模型（sw_m30lr1aug）在遠拍密集 G02 F1 0.995（現行 0.951），
近拍 / 其他場地變差 → 面板數 ≥ T 的影像用「外擴」或「現行 + 外擴」平均，其他用現行模型。
測試灰階 496 張中 ≥ 60 片的 75 張占 54% 面板、主版本灰階 hotspot 122 個中 59 個在這些圖。
用法：python gray_adapt.py   → 印出各門檻 / 混合方式的三場景 F1
"""
import json, os
import numpy as np
import gray_val as GV
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = ["sw_lr1aug_s0", "sw_lr1aug_s1", "sw_cslr1_s0", "sw_cslr1_s1"]
M30 = ["sw_m30lr1aug_s0", "sw_m30lr1aug_s1"]


def main():
    GV.evaluate(BASE, verbose=False)
    X, y, ids, folds = GV._DATA["X"], GV._DATA["y"], GV._DATA["ids"], GV._DATA["folds"]
    cnt = Counter(ids)
    per = {}
    for k in GV.FOLDS:
        m = np.isin(ids, folds[k])
        per[k] = (m, GV.scores(BASE, k, X, m), GV.scores(M30, k, X, m))
    print("%-28s %8s %8s %8s %24s" % ("設定", "fold0", "fold1", "fold2", "平均（全域 / ≤1 / ≤2）"))
    for name, T, mode in [("現行（基準）", 10 ** 9, None)] + [
            ("≥%d 片用 %s" % (T, mode), T, mode) for T in (30, 45, 60, 80) for mode in ("外擴", "平均")]:
        r = []
        for k in GV.FOLDS:
            m, pb, pm = per[k]
            img = ids[m]
            dense = np.array([cnt[i] >= T for i in img])
            alt = pm if mode == "外擴" else (pb * 4 + pm * 2) / 6
            s = np.where(dense, alt, pb)
            yk = y[m]
            r.append([GV.best_f1(yk, s)[0], GV.best_f1(yk, GV.capped(s, img, 1))[0], GV.best_f1(yk, GV.capped(s, img, 2))[0]])
        r = np.array(r)
        print("%-28s %8.3f %8.3f %8.3f %10.3f / %.3f / %.3f" % (name, r[0, 0], r[1, 0], r[2, 0], *r.mean(0)))
        if T == 60 and mode == "外擴":
            for k in GV.FOLDS:
                m = per[k][0]
                print("     fold %s：≥60 片的影像 %d 張、hotspot %d 個" % (
                    k, len({i for i in ids[m] if cnt[i] >= 60}), int(y[m][np.array([cnt[i] >= 60 for i in ids[m]])].sum())))


if __name__ == "__main__":
    main()
