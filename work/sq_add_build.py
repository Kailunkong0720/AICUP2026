# -*- coding: utf-8 -*-
"""12/1 主線：彩色面板「白亮小方框（單電池片熱斑）」只加候選。全自動規則，不讀排行榜已知集。
方框：sq_marker.py 環形比對 → 後處理（框內灰階平均 ≥ 225、框內比框線亮 ≥ 15、框外 2 px 內黑色暗縫 ≤ 5%）= work/sq_marker_hits_f.json
候選：base 沒選的彩色面板，面板內方框分數 ≥ t、偵測信心 ≥ 0.65，全部改標 hotspot（理由句同 conan_cx_build：最終檔彩色 hotspot 最常見那句）。
（評估：方框面板 45 片中 31 片已在 CX80 選片；排行榜反推已知集中有方框者 KT 14 / KF 5 —— 只拿來評估，不挑片。）
用法：python sq_add_build.py base=submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL.json out=... [t=14] [hits=sq_marker_hits_f.json]
"""
import collections, hashlib, json, os, sys
import color_base
from fs_eval import color_hot
from sq_marker_eval import panel_max

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def main(base, out, t=14.0, hits="sq_marker_hits_f.json"):
    M, d, keys, sel, by = panel_max(hits)
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cur, kj2obj = color_hot(S, d, sel, by)
    L = sorted([x for x in M if M[x] >= t and x not in cur and x in kj2obj and d[x[0]][x[1]]["conf"] >= 0.65], key=lambda x: -M[x])
    reason = collections.Counter(S[kk][i].get("reason") for x in cur for kk, i in [kj2obj[x]]).most_common(1)[0][0]
    for x in L:
        kk, i = kj2obj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
    json.dump(S, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False)
    print("base 彩色 hotspot %d；方框候選 %d：%s" % (len(cur), len(L), ", ".join("%s#%d" % (k.split("/")[-1][:-4], j) for k, j in L)))
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(os.path.join(ROOT, out), "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["out"], float(o.get("t", 14)), o.get("hits", "sq_marker_hits_f.json"))
