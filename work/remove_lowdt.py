# -*- coding: utf-8 -*-
"""只拿掉（11/27）：在保護區外（主版本 mix 名次 > protect）的目前彩色 hotspot 中，拿掉相對溫差 dt_peak 最低的 k 片（改回 solar_panel）。
依據：HDTA60U 證明「主版本邊界、但 dt 低」的面板只有約 14% 真；拿掉一片只要它真的機率 < 約 35% 就加分。
保護區內（≤ 790）不動：那裡很多已知真的 hotspot dt 本來就低。
用法：python remove_lowdt.py k=20 base=<提交檔> out=<輸出> [protect=790] [field=dt_dt_peak_scores.json]
"""
import hashlib, json, os, sys
import numpy as np
import syn_eval as SE
from fs_eval import color_hot

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def main(k, base, out, protect=790, field="dt_dt_peak_scores.json"):
    C_, d, keys, sel, by, KT, KF = SE.known()
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cur, kj2obj = color_hot(S, d, sel, by)
    f = json.load(open(os.path.join(HERE, field)))
    mix = np.array([sel[a][b]["mix"] for a, b in keys]); o = np.argsort(-mix, kind="stable")
    mr = {keys[n]: r + 1 for r, n in enumerate(o)}
    cand = sorted([x for x in cur if mr[x] > protect], key=lambda x: f[x[0]][str(x[1])])
    drop = cand[:k]
    for x in drop:
        a, i = kj2obj[x]; S[a][i] = {"label": "solar_panel", "points": S[a][i]["points"]}
    json.dump(S, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False)
    print("保護區外選片 %d；拿掉 dt 最低 %d 片（主版本名次中位 %d；已知真 %d / 已知假 %d）→ %s（SHA-256 %s）" % (
        len(cand), len(drop), np.median([mr[x] for x in drop]), len(set(drop) & KT), len(set(drop) & KF), out,
        hashlib.sha256(open(os.path.join(ROOT, out), "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o["k"]), o["base"], o["out"], int(o.get("protect", 790)), o.get("field", "dt_dt_peak_scores.json"))
