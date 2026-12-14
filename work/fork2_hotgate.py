# -*- coding: utf-8 -*-
"""[fork-2] 不分冷熱的異常分數（INP-Former 等）加「比同圖鄰片亮」門檻，再套最終檔選片公式（11/25 晚，主線交辦）。
理由：INP-Former / an_knn 這類異常分數不分方向，偏冷（紫色）、低對比的面板也會很高（10/28 an_knn 換進就是冷面板）；
hotspot 物理上一定比周圍熱 → 只讓「面板亮度比同圖面板中位數高」的面板吃到新分數（門檻事先固定 z > zmin，預設 0）。
亮度 z = 調色盤反推灰階、外框內平均，相對同圖彩色面板（(m − 中位數) / 標準差），同 fs_swaps.hot_direction。
分數：g = rank(新分數) × [z > zmin 或目前已選]（只限制換進：未選且不比同圖亮的面板新分數視為 0）；mode=avg 時再和 rank(hot_pdg) 平均。
選片與換片同 pdg3_build.py（0.75 mix + 0.25 g，保護 790 / 池 1400；換片 = 新公式 vs hot_pdg 重現公式的差，套到最終檔）。
用法：python fork2_hotgate.py field=inp_scores.json [mode=replace|avg] [zmin=0] [out=fork2_test_xxx.json]
"""
import collections, hashlib, json, os, sys
import numpy as np
from pdg_blend import rank01
from pdg3_build import select
import syn_eval as SE
from fs_eval import color_hot

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ZC = os.path.join(HERE, "fork2_hotz.json")


def hot_z(d, keys):
    if os.path.exists(ZC):
        z = json.load(open(ZC, encoding="utf-8"))
        return np.array([z[k][str(j)] for k, j in keys])
    from fs_swaps import hot_direction
    z = hot_direction(d, keys)
    out = {}
    for (k, j), v in z.items():
        out.setdefault(k, {})[str(j)] = round(v, 4)
    json.dump(out, open(ZC, "w", encoding="utf-8"))
    return np.array([z[(k, j)] for k, j in keys])


def main(field, mode="replace", zmin=0.0, out=None, base="FINAL_submission_AUTO_OBBT_EOP.json"):
    C, d, keys, sel, by, KT, KF = SE.known()
    z = hot_z(d, keys)
    new = json.load(open(os.path.join(HERE, field), encoding="utf-8"))
    f = np.array([new[k][str(j)] for k, j in keys])
    pdg = np.array([d[k][j]["hot_pdg"] for k, j in keys])
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cur, kj2obj = color_hot(S, d, sel, by)
    # 門檻只限制「換進」：目前未選且不比同圖亮的面板，新分數視為 0；目前已選的面板不受門檻影響
    # （第一版連已選面板也歸 0，會把「平均亮度不高但有局部熱區」的已選面板擠掉，self_both 換出 z 中位 −0.54、估 −10.6）
    incur = np.array([x in cur for x in keys])
    gate = (z > zmin) | incur
    g = rank01(f) * gate
    if mode == "avg":
        g = 0.5 * (rank01(pdg) + g)
    rep = select(d, sel, keys, pdg)
    nxt = select(d, sel, keys, g)
    gi = {x: v for x, v in zip(keys, g)}
    o_ = sorted((rep - nxt) & cur, key=lambda x: gi[x]); i_ = sorted((nxt - rep) - cur, key=lambda x: -gi[x])
    m = min(len(o_), len(i_)); o_, i_ = set(o_[:m]), set(i_[:m])
    zi = {x: v for x, v in zip(keys, z)}
    print("%s %s 門檻 z>%g（通過 %.1f%%）：換 %d｜換出∩已知真 %d、∩已知假 %d｜換進∩已知假 %d、∩已知真 %d｜估 Δ≈ %+.1f TP｜換進 z 中位 %.2f、換出 z 中位 %.2f" % (
        field, mode, zmin, 100 * gate.mean(), m, len(o_ & KT), len(o_ & KF), len(i_ & KF), len(i_ & KT),
        0.45 * len(i_ & KT) + 0.1 * len(i_ & KF) - 0.45 * len(o_ & KT) - 0.1 * len(o_ & KF),
        np.median([zi[x] for x in i_]) if i_ else 0, np.median([zi[x] for x in o_]) if o_ else 0))
    if out:
        reason = collections.Counter(S[k][i].get("reason") for x in cur for k, i in [kj2obj[x]]).most_common(1)[0][0]
        for x in o_:
            k, i = kj2obj[x]; S[k][i] = {"label": "solar_panel", "points": S[k][i]["points"]}
        for x in i_:
            k, i = kj2obj[x]; S[k][i] = {"label": "hotspot", "points": S[k][i]["points"], "reason": reason}
        path = os.path.join(ROOT, out)
        json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
        print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["field"], o.get("mode", "replace"), float(o.get("zmin", 0)), o.get("out"))
