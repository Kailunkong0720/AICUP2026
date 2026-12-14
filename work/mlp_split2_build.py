# -*- coding: utf-8 -*-
"""12/3 主線：校準 MLP 批內排序延伸（CALBOT10 +0.00055、M40 +0.00032 證實有效）。base = M40。
  MS60  ：SUPADD60（約 57% 真）依 MLP 名次後半
  MORIG15：原始選片（FF26LIS 已是 hotspot 者）中仍在 base、無方框，MLP 最低 15 片
用法：python mlp_split2_build.py
"""
import hashlib, json, os
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"
BASE = P + "PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10_HD2130RM4_CALBOT10_M40.json"
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
d, keys, sel, by = color_base.load()
ch = lambda f: color_hot(L(f), d, sel, by)[0]
MLP = json.load(open(os.path.join(HERE, "fork2_llpcal_mlp_iw5_scores.json"))); g = lambda x: MLP[x[0]][str(x[1])]
M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
S0 = L(BASE); cur, kj = color_hot(S0, d, sel, by)
s60 = ch(P + "PU80_RM80_SUPADD60.json") - ch(P + "PU80_RM80_SUPADD40.json")
r60 = sorted([x for x in s60 if x in cur and x not in M], key=g); MS60 = r60[:len(r60) // 2]
orig = ch("submission_AUTO_OBBT_EOP_FF26LIS.json")
ro = sorted([x for x in orig if x in cur and x not in M], key=g); MORIG = ro[:15]
print("SUPADD60 仍在 %d → 後半 %d（MLP %.3f–%.3f）；原始選片仍在無方框 %d → 最低 15（MLP %.3f–%.3f）" % (len(r60), len(MS60), g(MS60[0]), g(MS60[-1]), len(ro), g(MORIG[0]), g(MORIG[-1])))
for tag, R in (("MS60", MS60), ("MORIG15", MORIG)):
    S = json.loads(json.dumps(S0))
    for x in R:
        kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
    out = os.path.join(ROOT, BASE.replace(".json", "_%s.json" % tag)); assert not os.path.exists(out)
    json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("  %s：刪 %d → %s（SHA-256 %s）" % (tag, len(R), os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
