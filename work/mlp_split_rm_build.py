# -*- coding: utf-8 -*-
"""12/3 主線：用 fork-2 校準 MLP（fork2_llpcal_mlp_iw5_scores.json；CALBOT10 證實它在 CALADD20 批內有排序力：後 10 片約 14% 真、前 10 約 74%）
把最終檔中其他「排行榜實測約一半真」的批次各自切半，刪 MLP 名次後半（只刪仍在 base 選片、且無方框者）。base = CALBOT10。
  M40   ：SUPADD40（約 50%）後半
  MP40  ：PU40（約 50%）後半
  M90   ：SUPADD90（約 51%）後半（sup v4 名次切半已證實無效；改用 MLP）
  MSMALL：CX 1–20 / CX 61–80 / HDTA 11–20 / HDTA 61–80（各約 42–50%）各自後半合併
用法：python mlp_split_rm_build.py
"""
import hashlib, json, os
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"
BASE = P + "PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10_HD2130RM4_CALBOT10.json"
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
d, keys, sel, by = color_base.load()
ch = lambda f: color_hot(L(f), d, sel, by)[0]
MLP = json.load(open(os.path.join(HERE, "fork2_llpcal_mlp_iw5_scores.json"))); g = lambda x: MLP[x[0]][str(x[1])]
M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
S0 = L(BASE); cur, kj = color_hot(S0, d, sel, by)
H = "submission_AUTO_OBBT_EOP_FF26LI_HDTA%d.json"; B0 = "submission_AUTO_OBBT_EOP_FF26LIS_A80_"
def bottom(a, b):
    S = ch(a) - ch(b); rem = sorted([x for x in S if x in cur and x not in M], key=g)
    return rem[:len(rem) // 2]
sets = {
    "M40": bottom(P + "PU80_RM80_SUPADD40.json", P + "PU80_RM80_SUPADD20.json"),
    "MP40": bottom(P + "PU40.json", P + "PU20.json"),
    "M90": bottom(P + "PU80_RM80_SUPADD90.json", P + "PU80_RM80_SUPADD60.json"),
    "MSMALL": bottom(B0 + "CX20.json", "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json") + bottom("FINAL_" + B0 + "CX80.json", B0 + "CX60.json")
              + bottom(H % 20, H % 10) + bottom("FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json", "submission_AUTO_OBBT_EOP_FF26LIS_A60.json"),
}
json.dump({k: ["%s|%d" % x for x in v] for k, v in sets.items()}, open(os.path.join(HERE, "mlp_split_sets.json"), "w"))
for tag, R in sets.items():
    S = json.loads(json.dumps(S0))
    for x in R:
        kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
    out = os.path.join(ROOT, BASE.replace(".json", "_%s.json" % tag)); assert not os.path.exists(out)
    json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("%s：刪 %d（MLP %.3f–%.3f）→ %s（SHA-256 %s）" % (tag, len(R), min(map(g, R)), max(map(g, R)), os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
