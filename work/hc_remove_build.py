# -*- coding: utf-8 -*-
"""12/1 晚 主線：HC37 的建檔（排行榜已證實下降，只為重現 sup_llp 的標籤輸入）。
base 的彩色 hotspot 中，dt 加片（A80 − FF26LIS）與 CX 加片（CX80 − A80）各自剩下的無方框者，依 pu_marker 分數由低到高取一半改回 solar。
用法：python hc_remove_build.py base=<提交檔> out=<輸出>
"""
import hashlib, json, os, sys
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
o = dict(a.split("=", 1) for a in sys.argv[1:])
d, keys, sel, by = color_base.load()
PU = json.load(open(os.path.join(HERE, "pu_marker_scores.json")))
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8")); ch = lambda f: color_hot(L(f), d, sel, by)[0]
ff = ch("submission_AUTO_OBBT_EOP_FF26LIS.json"); a80 = ch("FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json"); cx80 = ch("FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json")
S = L(o["base"]); cur, kj = color_hot(S, d, sel, by)
P2 = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
rm = []
for G in (a80 - ff, cx80 - a80):
    G = sorted([x for x in G if x in cur and x not in P2], key=lambda x: PU[x[0]][str(x[1])])
    rm += G[:len(G) // 2]
for x in rm:
    kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
out = os.path.join(ROOT, o["out"]); assert not os.path.exists(out), "檔名已存在"
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("改回 solar %d → %s（SHA-256 %s）" % (len(rm), o["out"], hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
