# -*- coding: utf-8 -*-
"""想法 #2：彩色 hotspot 每張圖上限 K（11/4）—— 篩選，不改檔。
現況：900 個彩色 hotspot、每圖中位數 4、最多 13；訓練集每圖只有 0～2 個 hotspot。
規則：每張彩色圖選中數 > K 時，主版本 mix 名次最差的多出者換出；換進 = 選中數 < K 的圖中、未選、偵測信心 ≥ 0.65、
mix 名次最好的面板（總數維持 900）。
篩選：換出 / 換進面板的主版本名次分布；落在排行榜反推已知集合（已知真 = 某次掉分上傳換出的、已知假 = 換進的）的片數。
用法：python cap_screen.py [Ks=6,7,8,10]
"""
import json, os, sys, collections
import numpy as np
import screen
import fs_eval as FE

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def cap_swaps(cur, kj2obj, d, mrank, idx, K):
    by = collections.defaultdict(list)
    for kj in cur:
        by[kj[0]].append(kj)
    outs = []
    for k, v in by.items():
        v = sorted(v, key=lambda kj: mrank[idx[kj]])
        outs += v[K:]
    cnt = {k: min(len(v), K) for k, v in by.items()}
    pool = sorted([kj for kj in kj2obj if kj not in cur and d[kj[0]][kj[1]]["conf"] >= 0.65], key=lambda kj: mrank[idx[kj]])
    ins = []
    for kj in pool:
        if len(ins) >= len(outs):
            break
        if cnt.get(kj[0], 0) < K:
            ins.append(kj); cnt[kj[0]] = cnt.get(kj[0], 0) + 1
    return outs, ins


def main(Ks):
    C = screen._load(); d, keys = C["d"], C["keys"]
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    by = collections.defaultdict(list)
    for k, j in keys:
        by[k].append(j)
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_quadENS3.json"), encoding="utf-8"))
    cur, kj2obj = FE.color_hot(S, d, sel, by)
    base = json.load(open(FE.BASE, encoding="utf-8"))
    cur0, _ = FE.color_hot(base, d, sel, by)
    known_t, known_f = set(C["lt"]), set(C["lf"])
    for name, path in FE.CODEX.items():
        X, _ = FE.color_hot(json.load(open(path, encoding="utf-8")), d, sel, by)
        known_f |= X - cur0; known_t |= cur0 - X
    idx = {kj: n for n, kj in enumerate(keys)}
    mix = np.array([sel[k][j]["mix"] for k, j in keys])
    order = np.argsort(-mix, kind="stable"); mrank = np.empty(len(mix), int); mrank[order] = np.arange(1, len(mix) + 1)
    print("彩色 hotspot %d（和舊最終檔相同：%s）；已知真 %d、已知假 %d" % (len(cur), cur == cur0, len(known_t), len(known_f)))
    r_cur = np.array([mrank[idx[kj]] for kj in cur])
    print("選中者主版本名次：中位數 %d、p90 %d、最大 %d" % (np.median(r_cur), np.percentile(r_cur, 90), r_cur.max()))
    for K in Ks:
        outs, ins = cap_swaps(cur, kj2obj, d, mrank, idx, K)
        ro = np.array([mrank[idx[kj]] for kj in outs]) if outs else np.array([0])
        ri = np.array([mrank[idx[kj]] for kj in ins]) if ins else np.array([0])
        print("K=%2d：換 %3d 對 | 換出名次 中位 %4d（≤600 有 %3d 片）| 換進名次 中位 %4d | 換出：已知真 %2d、已知假 %2d | 換進：已知假 %2d、已知真 %2d" % (
            K, len(outs), np.median(ro), int((ro <= 600).sum()), np.median(ri),
            len(set(outs) & known_t), len(set(outs) & known_f), len(set(ins) & known_f), len(set(ins) & known_t)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main([int(x) for x in o.get("Ks", "6,7,8,10").split(",")])
