# -*- coding: utf-8 -*-
"""灰階：palette-DG（Codex fold 模型 of{k}_pdg_s23）能不能像彩色那樣「保護 + 邊界混合」加分（10/24）。
各場景（fold 0 遠拍 / 1 近拍 / 2 其他）比較：現行 gbest8 驗證版、palette-DG、機率平均、排名混合，
以及保護版（選 R 片 = 真 hotspot 數：前 protect × R 片固定用現行，其餘由混合排名從現行前 pool × R 名中挑）。
指標：AP、F1（全域最佳）、前 R 片對中。只在各場景內比較（不做跨場景合併，見 10/22 gzoom 教訓）。
"""
import numpy as np
import gray_val as GV
from pdg_blend import rank01

BASE = ["sw_lr1aug_s0", "sw_lr1aug_s1", "sw_cslr1_s0", "sw_cslr1_s1"]


def protected(sb, sp, R, w=0.25, protect=0.8, pool=2.0):
    o = np.argsort(-sb, kind="stable")
    fixed = list(o[:int(round(protect * R))])
    cand = o[int(round(protect * R)):int(round(pool * R))]
    bl = (1 - w) * rank01(sb) + w * rank01(sp)
    rest = cand[np.argsort(-bl[cand], kind="stable")][:R - len(fixed)]
    return np.array(fixed + list(rest))


def main():
    GV.evaluate(BASE, verbose=False)
    X, y, ids, folds = GV._DATA["X"], GV._DATA["y"], GV._DATA["ids"], GV._DATA["folds"]
    rows = {}
    for k in GV.FOLDS:
        m = np.isin(ids, folds[k]); yk = y[m]; R = int(yk.sum())
        sb = GV.scores(BASE, k, X, m); sp = GV.scores(["pdg_s23"], k, X, m)
        variants = {"現行": sb, "palette-DG": sp, "機率 0.8/0.2": 0.8 * sb + 0.2 * sp,
                    "排名 0.75/0.25": 0.75 * rank01(sb) + 0.25 * rank01(sp)}
        for name, s in variants.items():
            o = np.argsort(-s, kind="stable"); prec = np.cumsum(yk[o]) / np.arange(1, len(o) + 1)
            rows.setdefault(name, []).append((float((prec * yk[o]).sum() / R), GV.best_f1(yk, s)[0], int(yk[o][:R].sum()), R))
        for p in (0.7, 0.8, 0.9):
            sel = protected(sb, sp, R, protect=p)
            rows.setdefault("保護 %.0f%% + 邊界混合" % (p * 100), []).append((float("nan"), float("nan"), int(yk[sel].sum()), R))
    print("%-20s %s" % ("設定", "fold0 / fold1 / fold2：AP、F1、前 R 片對中"))
    for name, v in rows.items():
        print("%-20s %s｜對中合計 %d" % (name, "  ".join("%.3f %.3f %d/%d" % r for r in v), sum(r[2] for r in v)))


if __name__ == "__main__":
    main()
