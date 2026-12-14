# -*- coding: utf-8 -*-
"""想法 A 的探測檔（11/5）：彩色域分類器（color_pu.py v2，交叉配適）在「沒有排行榜證據的面板」上有沒有判斷力。
篩選（已知面板）不通過，但已知集合有偏差（palette-DG 已知部分 −0.0093、實際 +0.0030）→ 用一次上傳測真實判斷力。
規則：基礎 = FINAL_submission_quadENS3.json，只動彩色 hotspot 標籤；受保護主版本 mix 前 790；換出 = 目前選中、名次 > 790；
換進 = 未選、名次 ≤ 1,400、信心 ≥ 0.65；排除所有已知面板；依 v2 排名逐對交換，換進者需高出 0.05，最多 K = 10 對。
用法：python color_pu_swaps.py [K=10] [tag=v2] [out=submission_TC_colorpu10.json]
"""
import json, os, sys, hashlib
import numpy as np
import color_pu as CP

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(K, tag, out):
    I = CP.base_info(); keys, cur, mrank, kj2obj, d, S = I["keys"], I["cur"], I["mrank"], I["kj2obj"], I["d"], I["S"]
    s, n = CP.load_score(keys, tag); r = CP.rank01(s)
    idx = {kj: n_ for n_, kj in enumerate(keys)}
    known = set().union(*[f | t for f, t in I["groups"].values()])
    out_c = sorted([kj for kj in cur if mrank[idx[kj]] > 790 and kj not in known], key=lambda kj: r[idx[kj]])
    in_c = sorted([kj for kj in kj2obj if kj not in cur and kj not in known and mrank[idx[kj]] <= 1400 and d[kj[0]][kj[1]]["conf"] >= .65],
                  key=lambda kj: -r[idx[kj]])
    swaps = []
    for a, b in zip(out_c, in_c):
        if len(swaps) >= K or r[idx[b]] - r[idx[a]] <= .05:
            break
        swaps.append((a, b))
    print("%s（%d seed）；已知面板 %d 片排除；可換出 %d、可換進 %d → 換 %d 對" % (tag, n, len(known), len(out_c), len(in_c), len(swaps)))
    for a, b in swaps:
        print("   出 %s j%-3d 名次 %4d 分 %.3f ↔ 進 %s j%-3d 名次 %4d 分 %.3f" % (a[0][-12:-4], a[1], mrank[idx[a]], r[idx[a]], b[0][-12:-4], b[1], mrank[idx[b]], r[idx[b]]))
    reasons = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    res = json.loads(json.dumps(S))
    for a, b in swaps:
        k, i = kj2obj[a]; res[k][i]["label"] = "solar_panel"; res[k][i].pop("reason", None)
        k, i = kj2obj[b]; res[k][i]["label"] = "hotspot"; res[k][i]["reason"] = reasons["hotspot_eo_ok"]
    p = os.path.join(ROOT, out)
    json.dump(res, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("K", 10)), o.get("tag", "v2"), o.get("out", "submission_TC_colorpu10.json"))
