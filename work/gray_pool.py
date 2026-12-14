# -*- coding: utf-8 -*-
"""灰階候選設定的「以片數計」比較（10/22）：三場景平均 F1 讓 38 個 hotspot 的 fold 2 和 216 個的 fold 1 等權重，
這裡改看：各場景 AP、R-precision（取前「真 hotspot 數」片時對幾片）、以及三場景合併後固定選片數時的對中數。
用法：python gray_pool.py "設定A" "設定B" ...（設定 = 用 + 連接的模型標籤，同 gray_val.py）
"""
import sys
import numpy as np
import gray_val as GV


def main(cfgs):
    GV.evaluate(cfgs[0].split("+"), verbose=False)
    X, y, ids, folds = GV._DATA["X"], GV._DATA["y"], GV._DATA["ids"], GV._DATA["folds"]
    print("%-58s %s" % ("設定", "fold AP / 前 R 片對中（R = 真 hotspot 數）｜合併：選 N 片對中"))
    for c in cfgs:
        tags = c.split("+")
        S, Y, parts = [], [], []
        for k in GV.FOLDS:
            m = np.isin(ids, folds[k])
            s = GV.scores(tags, k, X, m); yk = y[m]
            o = np.argsort(-s); R = int(yk.sum())
            prec = np.cumsum(yk[o]) / np.arange(1, len(o) + 1)
            ap = float((prec * yk[o]).sum() / R)
            parts.append("f%s %.3f / %d/%d" % (k, ap, int(yk[o][:R].sum()), R))
            S.append(s); Y.append(yk)
        S, Y = np.concatenate(S), np.concatenate(Y)
        o = np.argsort(-S)
        tops = "  ".join("N%d→%d" % (n, int(Y[o][:n].sum())) for n in (300, 400, 444, 500))
        print("%-58s %s｜%s" % (c[:58], "  ".join(parts), tops))


if __name__ == "__main__":
    main(sys.argv[1:])
