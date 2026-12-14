# -*- coding: utf-8 -*-
"""12/1 晚 主線：PU 方框正例模型（pu_marker.py）分數 → 只加候選。未選、無方框、偵測信心 ≥ 0.65 的彩色面板依 PU 分數取前 k。
用法：python pu_add_build.py base=<提交檔> out=<輸出> k=20 [scores=pu_marker_scores.json]
"""
import collections, hashlib, json, os, sys
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
o = dict(a.split("=", 1) for a in sys.argv[1:])
d, keys, sel, by = color_base.load()
PU = json.load(open(os.path.join(HERE, o.get("scores", "pu_marker_scores.json"))))
P2 = set(A.panels(json.load(open(os.path.join(HERE, o.get("p2", "sq_cnn_hits_r2_f.json")))), sel, by))   # p2=（12/1 fork 重現用，預設不變）
S = json.load(open(os.path.join(ROOT, o["base"]), encoding="utf-8"))
cur, kj = color_hot(S, d, sel, by)
L = sorted([x for x in keys if x not in cur and x not in P2 and x in kj and d[x[0]][x[1]]["conf"] >= 0.65], key=lambda x: -PU[x[0]][str(x[1])])[:int(o["k"])]
reason = collections.Counter(S[kk][i].get("reason") for x in cur for kk, i in [kj[x]]).most_common(1)[0][0]
for x in L:
    kk, i = kj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
out = os.path.join(ROOT, o["out"])
assert not os.path.exists(out), "檔名已存在"
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("新增 %d（PU 分數 %.3f–%.3f）→ %s（SHA-256 %s）" % (len(L), PU[L[-1][0]][str(L[-1][1])], PU[L[0][0]][str(L[0][1])], o["out"], hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
