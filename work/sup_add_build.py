# -*- coding: utf-8 -*-
"""12/2 主線：監督式彩色模型分數（sup_color.py）→ 只加候選：未選、偵測信心 ≥ 0.65 的彩色面板依分數取前 k 改標 hotspot（理由句同 conan_cx_build）。
用法：python sup_add_build.py base=<提交檔> out=<輸出> k=20 [scores=sup_color_scores.json]
"""
import collections, hashlib, json, os, sys
import color_base
from fs_eval import color_hot
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
o = dict(a.split("=", 1) for a in sys.argv[1:])
d, keys, sel, by = color_base.load()
SC = json.load(open(os.path.join(HERE, o.get("scores", "sup_color_scores.json"))))
S = json.load(open(os.path.join(ROOT, o["base"]), encoding="utf-8")); cur, kj = color_hot(S, d, sel, by)
L = sorted([x for x in keys if x not in cur and x in kj and d[x[0]][x[1]]["conf"] >= 0.65], key=lambda x: -SC[x[0]][str(x[1])])[:int(o["k"])]
reason = collections.Counter(S[kk][i].get("reason") for x in cur for kk, i in [kj[x]]).most_common(1)[0][0]
for x in L:
    kk, i = kj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
out = os.path.join(ROOT, o["out"]); assert not os.path.exists(out), "檔名已存在"
json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print("新增 %d → %s（SHA-256 %s）" % (len(L), o["out"], hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
