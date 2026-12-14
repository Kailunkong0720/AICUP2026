# -*- coding: utf-8 -*-
"""多視角一致性模型（mvc，3 seed 平均）vs 現有灰階 gbest8 驗證版 vs 兩者 0.5/0.5 混合，逐 fold 比較（10/27）。
每個 fold 各自算（不跨 fold 合併排序）：AP、前 R 片對中、前 R/2 對中、每張圖再分近拍/遠拍時的組內 AP。
用法：python mvc_compare.py
"""
import os, json
import numpy as np
import gray_val as GV
from mv_train_check import BASE

HERE = os.path.dirname(os.path.abspath(__file__))


def metrics(y, s):
    o = np.argsort(-s, kind="stable"); R = int(y.sum())
    prec = np.cumsum(y[o]) / np.arange(1, len(o) + 1)
    return float((prec * y[o]).sum() / max(R, 1)), int(y[o][:R].sum()), int(y[o][:R // 2].sum()), R


def main():
    GV.evaluate(BASE, verbose=False)
    X, y, ids, folds = GV._DATA["X"], GV._DATA["y"], GV._DATA["ids"], GV._DATA["folds"]
    rows = {}
    for k in GV.FOLDS:
        m = np.isin(ids, folds[k]); yk = y[m]
        g8 = GV.scores(BASE, k, X, m)
        seeds = [np.load(os.path.join(HERE, "runs", "mvcval_f%s_lam1_s%d.npy" % (k, s))) for s in (0, 1, 2)
                 if os.path.exists(os.path.join(HERE, "runs", "mvcval_f%s_lam1_s%d.npy" % (k, s)))]
        mv = np.mean(seeds, 0)
        cand = {"gbest8": g8, "mvc3": mv}
        for w in (0.25, 0.5, 0.75):
            cand["ens%.2f" % w] = (1 - w) * g8 + w * mv
        for i, s in enumerate(seeds):
            cand["mvc_s%d" % i] = s
            cand["ens0.5_s%d" % i] = 0.5 * g8 + 0.5 * s
        # 每張圖面板數分組（近拍 ≤ 20 片 / 遠拍 > 20 片）
        img = ids[m]; u, inv, cnt = np.unique(img, return_inverse=True, return_counts=True)
        dense = cnt[inv] > 20
        print("\nfold %s（面板 %d，hotspot %d；遠拍面板 %d / hotspot %d）" % (k, len(yk), int(yk.sum()), int(dense.sum()), int(yk[dense].sum())))
        print("  %-12s %6s %8s %8s | %8s %8s" % ("分數", "AP", "前R對中", "前R/2", "近拍AP", "遠拍AP"))
        rows[k] = {}
        for name, s in cand.items():
            ap, hit, hit2, R = metrics(yk, s)
            apc = metrics(yk[~dense], s[~dense])[0] if yk[~dense].sum() else float("nan")
            apd = metrics(yk[dense], s[dense])[0] if yk[dense].sum() else float("nan")
            rows[k][name] = dict(ap=ap, hits=hit, hits_half=hit2, R=R, ap_close=apc, ap_dense=apd)
            print("  %-12s %6.3f %4d/%-3d %4d/%-3d | %8.3f %8.3f" % (name, ap, hit, R, hit2, R // 2, apc, apd))
    json.dump(rows, open(os.path.join(HERE, "mvc_compare.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
