# -*- coding: utf-8 -*-
"""影像層級的熱點密度（11/7）。彩色 GT 每張圖的 hotspot 數差很多（標註者標醒目的畫面），cap_screen 也發現：熱點多的圖裡多選的片大多是已知真。
所以測試反向做法：同一張圖其他面板分數越高，這片就越可能是真的。只用來篩選，不改任何繳交檔。
特徵（都排除自己）：同圖被選中的片數 fcount、同圖被選比例 frate、同圖其他面板的平均分數名次 fsoft。
指標：已知真 / 已知假的 AUC（有 mix 當對照）；保護前 790、池 1,400 的邊界換片時，換進已知假、換出已知真的片數（隨機基準 K=30：11 / 14）。
用法：python frame_prior.py [K=30]
"""
import collections, json, os, sys
import numpy as np
from pdg_blend import rank01
from hotspot_cls import auc
import screen
import fs_eval as FE

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(K):
    C = screen._load(); d, keys = C["d"], C["keys"]
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    by = collections.defaultdict(list)
    for k, j in keys:
        by[k].append(j)
    S = json.load(open(FE.BASE, encoding="utf-8"))
    cur, kj2obj = FE.color_hot(S, d, sel, by)
    sets = {"lf/lt": (set(C["lf"]), set(C["lt"]))}
    for name, path in FE.CODEX.items():
        X, _ = FE.color_hot(json.load(open(path, encoding="utf-8")), d, sel, by)
        sets[name] = (X - cur, cur - X)
    known_f = set().union(*[f for f, _ in sets.values()]); known_t = set().union(*[t for _, t in sets.values()])
    idx = {kj: n for n, kj in enumerate(keys)}
    mix = np.array([sel[k][j]["mix"] for k, j in keys])
    order = np.argsort(-mix, kind="stable"); mrank = np.empty(len(mix), int); mrank[order] = np.arange(1, len(mix) + 1)
    r = rank01(mix)
    N = len(keys)
    fcount, frate, fsoft = np.zeros(N), np.zeros(N), np.zeros(N)
    for k, js in by.items():
        ii = np.array([idx[(k, j)] for j in js])
        sel_flag = np.array([(k, j) in cur for j in js], float)
        for a, i in enumerate(ii):
            o = np.delete(np.arange(len(ii)), a)
            if len(o) == 0:
                continue
            fcount[i] = sel_flag[o].sum(); frate[i] = sel_flag[o].mean(); fsoft[i] = r[ii[o]].mean()
    per = collections.Counter(k for k, _ in cur)
    v = np.array(list(per.values()))
    print("彩色 hotspot %d、影像 %d 張；每張選中 中位 %d、p90 %d、最多 %d；已知假 %d、已知真 %d" % (len(cur), len(per), np.median(v), np.percentile(v, 90), v.max(), len(known_f), len(known_t)))
    fields = {"mix": mix, "fcount": fcount, "frate": frate, "fsoft": fsoft, "random": np.random.RandomState(0).rand(N)}
    for lam in (.1, .2, .3, .5):
        fields["mix+%.1fcnt" % lam] = r + lam * rank01(fcount)
        fields["mix+%.1fsoft" % lam] = r + lam * rank01(fsoft)
    print("\n%-14s %s" % ("AUC", "  ".join("%-13s" % n for n in sets)))
    for f, x in fields.items():
        row = []
        for n, (F, T) in sets.items():
            ii = [idx[kj] for kj in F | T if kj in idx]
            y = np.array([keys[i] in T for i in ii], int)
            row.append("%.3f(%d/%d)" % (auc(y, x[ii]), y.sum(), len(y) - y.sum()) if 0 < y.sum() < len(y) else "-")
        print("%-14s %s" % (f, "  ".join("%-13s" % c for c in row)))
    # 只看邊界區（名次 600～1400）：mix 幾乎不分的地方，影像密度還有沒有資訊
    band = [i for i in range(N) if 600 <= mrank[i] <= 1400]
    print("\n邊界區（名次 600～1400）內 已知真 vs 已知假：")
    ii = [i for i in band if keys[i] in known_f | known_t]
    y = np.array([keys[i] in known_t for i in ii], int)
    for f in ("mix", "fcount", "frate", "fsoft", "random"):
        print("   %-8s AUC %.3f（%d 真 / %d 假）" % (f, auc(y, fields[f][ii]), y.sum(), len(y) - y.sum()))
    # 偏差檢查：已知集合是不是集中在少數幾張圖
    ct = collections.Counter(keys[i][0] for i in ii)
    print("   這些已知片分布在 %d 張圖；最多的一張 %d 片" % (len(ct), max(ct.values())))
    print("\n保護前 790、池 1,400、K=%d（隨機基準：換進已知假 11、換出已知真 14）：" % K)
    for f in fields:
        if f == "mix":
            continue
        rr = rank01(fields[f])
        out_c = sorted([kj for kj in cur if mrank[idx[kj]] > 790], key=lambda kj: rr[idx[kj]])
        in_c = sorted([kj for kj in kj2obj if kj not in cur and mrank[idx[kj]] <= 1400 and d[kj[0]][kj[1]]["conf"] >= 0.65], key=lambda kj: -rr[idx[kj]])
        sw = []
        for a, b in zip(out_c, in_c):
            if len(sw) >= K or rr[idx[b]] - rr[idx[a]] <= .05:
                break
            sw.append((a, b))
        ins = {b for _, b in sw}; outs = {a for a, _ in sw}
        print("  %-14s 換 %2d 對：換進 已知假 %2d、已知真 %2d；換出 已知真 %2d、已知假 %2d" % (f, len(sw), len(ins & known_f), len(ins & known_t), len(outs & known_t), len(outs & known_f)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("K", 30)))
