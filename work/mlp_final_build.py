# -*- coding: utf-8 -*-
"""12/3 主線：CALBOT10 之後的校準 MLP 批內切半（重現用，一次產生）。所有名單都在 base（CALBOT10）上計算：
各批中仍在 base 選片、且無方框者，依 fork-2 校準 MLP（fork2_llpcal_mlp_iw5_scores.json）由低到高排序，取前一半（後半名次）改回 solar：
  M40   ：SUPADD40（+0.00032 證實）
  MP40  ：PU40（+0.00093）
  MSMALL：CX 1–20、CX 61–80、HDTA 11–20、HDTA 61–80 各自後半（+0.00007）
  MH110 ：HDTA 1–10（≈ 0）
依序套用（彼此不重疊）→ …_CALBOT10_M40_MP40_MSMALL_MH110.json
用法：python mlp_final_build.py [base=] [out=]
"""
import hashlib, json, os, sys
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"
F = P + "PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10_HD2130RM4_CALBOT10"
O = dict(a.split("=", 1) for a in sys.argv[1:])
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
d, keys, sel, by = color_base.load()
ch = lambda f: color_hot(L(f), d, sel, by)[0]
MLP = json.load(open(os.path.join(HERE, "fork2_llpcal_mlp_iw5_scores.json"))); g = lambda x: MLP[x[0]][str(x[1])]
M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
S = L(O.get("base", F + ".json")); cur, kj = color_hot(S, d, sel, by)
H = "submission_AUTO_OBBT_EOP_FF26LI_HDTA%d.json"; B0 = "submission_AUTO_OBBT_EOP_FF26LIS_A80_"
def bottom(a, b):
    s = ch(a) - ch(b); rem = sorted([x for x in s if x in cur and x not in M], key=g); return rem[:len(rem) // 2]
R = (bottom(P + "PU80_RM80_SUPADD40.json", P + "PU80_RM80_SUPADD20.json")
     + bottom(P + "PU40.json", P + "PU20.json")
     + bottom(B0 + "CX20.json", "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json") + bottom("FINAL_" + B0 + "CX80.json", B0 + "CX60.json")
     + bottom(H % 20, H % 10) + bottom("FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json", "submission_AUTO_OBBT_EOP_FF26LIS_A60.json")
     + bottom(H % 10, "FINAL_submission_AUTO_OBBT_EOP_FF26LI.json"))
assert len(R) == len(set(R))
for x in R:
    kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
out = os.path.join(ROOT, O.get("out", F + "_M40_MP40_MSMALL_MH110.json")); assert not os.path.exists(out), "檔名已存在"
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("刪 %d → %s（SHA-256 %s）" % (len(R), os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
