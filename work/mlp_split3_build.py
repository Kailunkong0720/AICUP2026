# -*- coding: utf-8 -*-
"""12/3 主線：校準 MLP 批內排序延伸第 3 輪（CALBOT10 +.00055、M40 +.00032、MP40 +.00093）。base = M40_MP40。
每個「排行榜實測真比例已知」的批次，依 fork-2 MLP 名次刪後半（只刪仍在 base、無方框者）：
  MS20 SUPADD20（約 65%）｜MP20 PU20（約 65%）｜MP60 PU60（約 73%）｜MH4160 HDTA 41–60（約 60%）｜MH110 HDTA 1–10（剩下約 51%）
用法：python mlp_split3_build.py
"""
import hashlib, json, os
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"
BASE = P + "PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10_HD2130RM4_CALBOT10_M40_MP40.json"
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
d, keys, sel, by = color_base.load()
ch = lambda f: color_hot(L(f), d, sel, by)[0]
MLP = json.load(open(os.path.join(HERE, "fork2_llpcal_mlp_iw5_scores.json"))); g = lambda x: MLP[x[0]][str(x[1])]
M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
S0 = L(BASE); cur, kj = color_hot(S0, d, sel, by)
H = "submission_AUTO_OBBT_EOP_FF26LI_HDTA%d.json"
def bottom(a, b):
    S = ch(a) - ch(b); rem = sorted([x for x in S if x in cur and x not in M], key=g); return rem[:len(rem) // 2], len(rem)
specs = {"MS20": (P + "PU80_RM80_SUPADD20.json", P + "PU80_RM80.json"), "MP20": (P + "PU20.json", P[:-1] + ".json"),
         "MP60": (P + "PU60_RM50.json", P + "PU40_RM50.json"), "MH4160": (H % 60, H % 40), "MH110": (H % 10, "FINAL_submission_AUTO_OBBT_EOP_FF26LI.json")}
sets = {}
for tag, (a, b) in specs.items():
    R, n = bottom(a, b); sets[tag] = ["%s|%d" % x for x in R]
    S = json.loads(json.dumps(S0))
    for x in R:
        kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
    out = os.path.join(ROOT, BASE.replace(".json", "_%s.json" % tag)); assert not os.path.exists(out)
    json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("%-7s 仍在 %2d → 刪 %2d（MLP %.3f–%.3f）SHA %s" % (tag, n, len(R), min(map(g, R)) if R else 0, max(map(g, R)) if R else 0, hashlib.sha256(open(out, "rb").read()).hexdigest()[:16].upper()))
json.dump(sets, open(os.path.join(HERE, "mlp_split3_sets.json"), "w"))
