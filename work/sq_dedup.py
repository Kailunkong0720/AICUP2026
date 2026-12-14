# -*- coding: utf-8 -*-
"""方框 CNN 下一輪訓練用的正例（12/10 補存；12/1 原為臨時指令）：同一張圖內，與已保留的點在 x、y 兩方向都相距 6 px 以內者視為同一個方框，信心高者優先保留。
輸入 sq_cnn_hits_f.json（第 1 輪偵測、過濾後）→ 輸出 sq_pos_r2.json（192 個，和 12/1 存檔的內容相同）。
用法：python sq_dedup.py [in=sq_cnn_hits_f.json] [out=sq_pos_r2.json] [r=6]"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); o = dict(a.split("=", 1) for a in sys.argv[1:])
H = json.load(open(os.path.join(HERE, o.get("in", "sq_cnn_hits_f.json")))); r = float(o.get("r", 6)); P = {}
for k, v in H.items():
    keep = []
    for p in sorted(v, key=lambda q: -q[2]):              # 信心高者優先
        if all(max(abs(p[0] - q[0]), abs(p[1] - q[1])) > r for q in keep):
            keep.append(p)
    P[k] = keep
json.dump(P, open(os.path.join(HERE, o.get("out", "sq_pos_r2.json")), "w")); print("正例 %d → %s" % (sum(map(len, P.values())), o.get("out", "sq_pos_r2.json")))
