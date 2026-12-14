# -*- coding: utf-8 -*-
"""12/2 主線：OVGR = 最終檔 CALADD20 + OVFIX（fork-3 刪 2 個碎片 hotspot）+ GRAY2（灰階 LLP 近拍 p ≥ .4 兩片），不含 GPS。
用法：python ovgr_build.py
"""
import collections, hashlib, json, os
from gray_llp import gray_hot
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20"
S = json.load(open(os.path.join(ROOT, P + "_OVFIX.json"), encoding="utf-8"))
d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
col = {k for k, v in d.items() if any(o.get("color") for o in v)}
gk = sorted(k for k in d if "/IR/" in k and k not in col)
gcur, gkj = gray_hot(S, d, gk); GL = json.load(open(os.path.join(HERE, "gray_llp_scores.json")))
greason = collections.Counter(S[a][b].get("reason") for x in gcur for a, b in [gkj[x]]).most_common(1)[0][0]
GR = sorted(x for x in gkj if x not in gcur and len(d[x[0]]) <= 40 and GL["%s|%d" % x] >= 0.4)
for x in GR:
    a, b = gkj[x]; S[a][b] = {"label": "hotspot", "points": S[a][b]["points"], "reason": greason}
out = os.path.join(ROOT, P + "_OVGR.json"); assert not os.path.exists(out)
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("GRAY %s → %s（SHA-256 %s）" % (GR, os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
