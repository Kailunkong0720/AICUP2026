# -*- coding: utf-8 -*-
"""12/2 主線：COMBO2 = 最終檔 CALADD20 + OVFIX（fork-3：刪 2 個碎片 hotspot 框）+ GRAY2（灰階 LLP 近拍 p ≥ .4 兩片）+ GPS（灰階 solar 寬 +0.2 px）。
FS3 經 fork-3 檢查為接縫誤判（加上中心 4 px 暗縫過濾後為 0 片）→ 不含。
用法：python combo2_build.py
"""
import collections, hashlib, json, os, sys
import numpy as np
from gray_llp import gray_hot
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from edge_bias import shift_edges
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
n = 0
for k in S:
    if "/IR/" not in k or k in col: continue
    for i, o in enumerate(S[k]):
        if o["label"] != "solar_panel": continue
        p = shift_edges(o["points"], -0.1, 0.1, 0.0, 0.0)
        S[k][i] = dict(o, points=[[round(float(np.clip(x, 0, 640)), 2), round(float(np.clip(y, 0, 512)), 2)] for x, y in p]); n += 1
out = os.path.join(ROOT, P + "_COMBO2.json"); assert not os.path.exists(out)
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("GRAY %s、GPS %d 片 → %s（SHA-256 %s）" % (GR, n, os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
