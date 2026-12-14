# -*- coding: utf-8 -*-
"""12/3 主線：自適應分組檢測（依「當初選出該批的模型」名次切半，刪後半段）。base = 最終檔 HD2130RM4。
  CALBOT10 ：CALADD20（約 44% 真）依 fork-2 MLP 分數的後 10 片
  S90BOT15 ：SUPADD90（約 51% 真）依 sup_color v4 分數的後 15 片
  PU40BOT10：PU40（約 50% 真）依 PU 分數的後 10 片
（只刪仍在 base 選片、且無方框者；外框不動。名單由 split_bottom_halves.json 記錄。）
用法：python split_half_rm_build.py
"""
import hashlib, json, os
import color_base
from fs_eval import color_hot
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10_HD2130RM4"
d, keys, sel, by = color_base.load()
SB = json.load(open(os.path.join(HERE, "split_bottom_halves.json")))
for tag, key in (("CALBOT10", "cal"), ("S90BOT15", "s90"), ("PU40BOT10", "pu40")):
    S = json.load(open(os.path.join(ROOT, P + ".json"), encoding="utf-8")); cur, kj = color_hot(S, d, sel, by)
    R = [(s.split("|")[0], int(s.split("|")[1])) for s in SB[key]]
    R = [x for x in R if x in cur]
    for x in R:
        kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
    out = os.path.join(ROOT, P + "_%s.json" % tag); assert not os.path.exists(out)
    json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("%s：刪 %d → %s（SHA-256 %s）" % (tag, len(R), os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
