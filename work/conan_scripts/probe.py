# -*- coding: utf-8 -*-
"""DINOv3 凍結特徵 + 線性分類器（= 本機 dino3_probe.py，遠端大骨幹版）。
訓練 Xg + Xc 兩視角（同一 y），StandardScaler + LR(balanced, max_iter 3000)，C 掃 {0.0003, 0.001, 0.003, 0.01}（最佳在邊界就往外多掃一格），
留出 G04 驗證：灰階 / 上色 AP、前 n 名命中；選上色 AP 最好的 C → 全資料重擬合 → 對 Xt 打分。
輸出 results/dino3_probe_<arch>_scores.json、results/probe_<arch>_g04.npz（留出 G04 的預測，方便主 session 做組合評估）
用法：python probe.py arch=vith|vit7b
"""
import os, sys, time
import numpy as np
import common as K


def fit(Xtr, ytr, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(sc.transform(Xtr), ytr)
    return lambda F_: clf.predict_proba(sc.transform(F_))[:, 1]


def main(arch):
    from sklearn.metrics import average_precision_score as AP
    t0 = time.time()
    Fs = K.all_feats(arch)
    Fg, Fc, Ft = Fs["Fg"], Fs["Fc"], Fs["Ft"]
    d = K.load_bundle("y", "grp", "tkeys")
    y, grp, tkeys = d["y"].astype(int), d["grp"], d["tkeys"]
    va = grp == "G04"; tr = ~va; n = int(y[va].sum())
    print("%s 特徵 %s；訓練 %d（hotspot %d）、留出 G04 %d（hotspot %d）" % (arch, Fg.shape, tr.sum(), y[tr].sum(), va.sum(), n), flush=True)
    res = {}

    def run(C):
        pr = fit(np.concatenate([Fg[tr], Fc[tr]]), np.concatenate([y[tr], y[tr]]), C)
        r = {}
        for nm, F_ in (("gray", Fg[va]), ("color", Fc[va])):
            p = pr(F_); top = np.argsort(-p)[:n]
            r[nm] = (AP(y[va], p), int(y[va][top].sum()), p)
        res[C] = r
        print("C=%g｜灰階 AP %.3f、前 %d 命中 %d｜上色 AP %.3f、前 %d 命中 %d（%.0f s）" % (
            C, r["gray"][0], n, r["gray"][1], r["color"][0], n, r["color"][1], time.time() - t0), flush=True)

    grid = [0.0003, 0.001, 0.003, 0.01]
    for C in grid:
        run(C)
    while True:
        best = max(res, key=lambda c: res[c]["color"][0])
        if best == min(res) and best > 1e-5:
            run(best / 3.333)
        elif best == max(res) and best < 1:
            run(best * 3)
        else:
            break
    best = max(res, key=lambda c: res[c]["color"][0])
    print("選定 C=%g（上色 AP %.3f、命中 %d）" % (best, res[best]["color"][0], res[best]["color"][1]), flush=True)
    np.savez(os.path.join(K.RES, "probe_%s_g04.npz" % arch), C=best, y=y[va], p_gray=res[best]["gray"][2], p_color=res[best]["color"][2],
             Cs=np.array(sorted(res)), ap_gray=np.array([res[c]["gray"][0] for c in sorted(res)]),
             ap_color=np.array([res[c]["color"][0] for c in sorted(res)]), hit_gray=np.array([res[c]["gray"][1] for c in sorted(res)]),
             hit_color=np.array([res[c]["color"][1] for c in sorted(res)]))
    pr = fit(np.concatenate([Fg, Fc]), np.concatenate([y, y]), best)
    path = os.path.join(K.RES, "dino3_probe_%s_scores.json" % arch)
    m = K.to_json(tkeys, pr(Ft), path)
    print("→ %s（C=%g，%d 片，%.0f s）" % (path, best, m, time.time() - t0), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("arch", "vith"))
