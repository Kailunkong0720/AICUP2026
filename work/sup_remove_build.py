# -*- coding: utf-8 -*-
"""12/2 主線：SUPRM37 的建檔（排行榜已證實下降，只為重現第 2 版監督模型的標籤輸入）。
目前選片中無方框者依 sup_color_scores 由低到高取前 60，只保留原始選片（FF26LIS 的彩色 hotspot）改回 solar_panel。
用法：python sup_remove_build.py base=<提交檔> out=<輸出> [n=60]
"""
import hashlib, json, os, sys
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
o = dict(a.split("=", 1) for a in sys.argv[1:])
d, keys, sel, by = color_base.load()
SC = json.load(open(os.path.join(HERE, o.get("scores", "sup_color_scores.json"))))
ff = color_hot(json.load(open(os.path.join(ROOT, "submission_AUTO_OBBT_EOP_FF26LIS.json"), encoding="utf-8")), d, sel, by)[0]
M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
S = json.load(open(os.path.join(ROOT, o["base"]), encoding="utf-8")); cur, kj = color_hot(S, d, sel, by)
C = sorted([x for x in cur if x not in M], key=lambda x: SC[x[0]][str(x[1])])[:int(o.get("n", 60))]
R = [x for x in C if x in ff]
for x in R:
    kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
out = os.path.join(ROOT, o["out"]); assert not os.path.exists(out), "檔名已存在"
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("改回 solar %d → %s（SHA-256 %s）" % (len(R), o["out"], hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
