# -*- coding: utf-8 -*-
"""12/3 主線：用校準 MLP 從「排行榜證實整批未過損益平衡」的加片批次中撿回前段（MLP 已在 CALADD20 / SUPADD40 / PU40 證實有批內排序力）。
base = MP40_MSMALL（目前最佳組合）。只加仍未選、偵測信心 ≥ .65 的彩色面板；理由句同其他彩色 hotspot。
  MA120：SUPADD120（30 片，約 38% 真）MLP 前 10
  MAF3 ：F3OUT20（20 片，約 25% 真）MLP 前 5
用法：python mlp_readd_build.py
"""
import collections, hashlib, json, os
import color_base
from fs_eval import color_hot
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"
BASE = P + "PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10_HD2130RM4_CALBOT10_M40_MP40_MSMALL.json"
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
d, keys, sel, by = color_base.load()
ch = lambda f: color_hot(L(f), d, sel, by)[0]
MLP = json.load(open(os.path.join(HERE, "fork2_llpcal_mlp_iw5_scores.json"))); g = lambda x: MLP[x[0]][str(x[1])]
S0 = L(BASE); cur, kj = color_hot(S0, d, sel, by)
reason = collections.Counter(S0[kk][i].get("reason") for x in cur for kk, i in [kj[x]]).most_common(1)[0][0]
def top(a, b, k):
    S = ch(a) - ch(b); cand = sorted([x for x in S if x not in cur and x in kj and d[x[0]][x[1]]["conf"] >= 0.65], key=lambda x: -g(x))
    return cand[:k], len(cand)
specs = {"MA120": (P + "PU80_RM80_SUPADD120.json", P + "PU80_RM80_SUPADD90.json", 10), "MAF3": (P + "F3OUT20.json", P[:-1] + ".json", 5)}
for tag, (a, b, k) in specs.items():
    R, n = top(a, b, k)
    S = json.loads(json.dumps(S0))
    for x in R:
        kk, i = kj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
    out = os.path.join(ROOT, BASE.replace(".json", "_%s.json" % tag)); assert not os.path.exists(out)
    json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("%s：批內未選 %d → 加 %d（MLP %.3f–%.3f）SHA %s" % (tag, n, len(R), g(R[-1]), g(R[0]), hashlib.sha256(open(out, "rb").read()).hexdigest()[:16].upper()))
