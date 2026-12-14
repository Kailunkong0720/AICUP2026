# -*- coding: utf-8 -*-
"""印出某個分數欄位在彩色 IR 面板中「第 N 高」的值，當作 build_submission 的門檻（取前 N 個）。
用法：python tools/topn_threshold.py <預測檔> <欄位> <N>
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(os.path.join(HERE, sys.argv[1]), encoding="utf-8"))
s = np.sort([o[sys.argv[2]] for v in d.values() for o in v if o.get("color")])[::-1]
print(float(s[int(sys.argv[3]) - 1]))
