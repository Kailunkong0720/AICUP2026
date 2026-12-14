# -*- coding: utf-8 -*-
"""12/3 主線：CALBOT10 的正式建檔（重現用）。CALADD20 新增的彩色 hotspot 中，仍在 base 選片、且無方框者，
依 fork-2 校準 MLP（fork2_llpcal_mlp_iw5_scores.json）分數排序，後半改回 solar。base 預設 HD2130RM4。
用法：python cal_bot_build.py [base=] [out=]
"""
import hashlib, json, os, sys
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10"
O = dict(a.split("=", 1) for a in sys.argv[1:])
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
d, keys, sel, by = color_base.load()
ch = lambda f: color_hot(L(f), d, sel, by)[0]
seg = ch(P + "_CALADD20.json") - ch(P + ".json")
MLP = json.load(open(os.path.join(HERE, "fork2_llpcal_mlp_iw5_scores.json")))
M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
S = L(O.get("base", P + "_CALADD20_OVCXRM10_HD2130RM4.json")); cur, kj = color_hot(S, d, sel, by)
rem = sorted([x for x in seg if x in cur and x not in M], key=lambda x: -MLP[x[0]][str(x[1])])
R = rem[len(rem) // 2:]
for x in R:
    kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
out = os.path.join(ROOT, O.get("out", P + "_CALADD20_OVCXRM10_HD2130RM4_CALBOT%d.json" % len(R))); assert not os.path.exists(out), "檔名已存在"
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("CALADD20 %d 片、仍選無方框 %d → 刪後半 %d → %s（SHA-256 %s）" % (len(seg), len(rem), len(R), os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
