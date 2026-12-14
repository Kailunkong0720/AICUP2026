# -*- coding: utf-8 -*-
"""12/3 主線：把「失敗的刪片測試」本身當作新的約五成真批次，再用校準 MLP 切半刪後半（只刪仍在 base、無方框者）。base = MP40_MSMALL_MH110。
  MHC   ：HC37（PU80_RM80 → HC37 被刪的 37 片，約 54% 真）
  MGTCX ：GTCXRM10（約 50% 真）
  MS90B ：S90BOT15（約 53% 真）
  MPU80R：PU80RM11（約 57% 真）
用法：python mlp_split4_build.py
"""
import hashlib, json, os
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"
B90 = P + "PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10"
BASE = B90 + "_CALADD20_OVCXRM10_HD2130RM4_CALBOT10_M40_MP40_MSMALL_MH110.json"
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
d, keys, sel, by = color_base.load()
ch = lambda f: color_hot(L(f), d, sel, by)[0]
MLP = json.load(open(os.path.join(HERE, "fork2_llpcal_mlp_iw5_scores.json"))); g = lambda x: MLP[x[0]][str(x[1])]
M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
S0 = L(BASE); cur, kj = color_hot(S0, d, sel, by)
specs = {"MHC": (P + "PU80_RM80.json", P + "PU80_RM80_HC37.json"),
         "MGTCX": (B90 + ".json", B90 + "_GTCXRM10.json"),
         "MS90B": (B90 + "_CALADD20_OVCXRM10_HD2130RM4.json", B90 + "_CALADD20_OVCXRM10_HD2130RM4_S90BOT15.json"),
         "MPU80R": (B90 + "_CALADD20_OVCXRM10.json", B90 + "_CALADD20_OVCXRM10_PU80RM11.json")}
used = set()
for tag, (a, b) in specs.items():
    s = ch(a) - ch(b); rem = sorted([x for x in s if x in cur and x not in M and x not in used], key=g); R = rem[:len(rem) // 2]; used |= set(R)
    S = json.loads(json.dumps(S0))
    for x in R:
        kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
    out = os.path.join(ROOT, BASE.replace(".json", "_%s.json" % tag)); assert not os.path.exists(out)
    json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("%-6s 批 %2d 片、仍在 %2d → 刪後半 %2d（MLP %.3f–%.3f）SHA %s" % (tag, len(s), len(rem), len(R), g(R[0]) if R else 0, g(R[-1]) if R else 0, hashlib.sha256(open(out, "rb").read()).hexdigest()[:16].upper()))
