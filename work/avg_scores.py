# -*- coding: utf-8 -*-
"""把多個 {影像: {面板序號: 分數}} 分數檔做「排名平均」（11/25；多 seed 平均，降低 seed 變異）。
用法：python avg_scores.py out=<輸出.json> <分數檔1> <分數檔2> ...
"""
import json, os, sys
import numpy as np
from pdg_blend import rank01

HERE = os.path.dirname(os.path.abspath(__file__))
o = [a for a in sys.argv[1:] if a.startswith("out=")][0][4:]
fs = [a for a in sys.argv[1:] if not a.startswith("out=")]
S = [json.load(open(os.path.join(HERE, f), encoding="utf-8")) for f in fs]
keys = [(k, j) for k in sorted(S[0]) for j in S[0][k]]
R = np.mean([rank01(np.array([s[k][j] for k, j in keys])) for s in S], 0)
C = np.corrcoef([[s[k][j] for k, j in keys] for s in S]) if len(S) > 1 else None
out = {}
for (k, j), v in zip(keys, R):
    out.setdefault(k, {})[j] = round(float(v), 6)
json.dump(out, open(os.path.join(HERE, o), "w", encoding="utf-8"))
print("→ %s（%d 檔、%d 片）；檔間相關 %s" % (o, len(S), len(keys), None if C is None else np.round(C, 3).tolist()))
