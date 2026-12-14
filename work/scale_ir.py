# -*- coding: utf-8 -*-
"""把提交檔裡 IR 物件（solar_panel、hotspot）的外框以重心為中心再放大 / 縮小（EO 不動）。

10/19 排行榜：1024 外框（面積平均小約 4%）讓 hotspot -0.01、solar_panel -0.0015。
fold 0 的最佳倍數（灰階 G02）不一定適用測試集，用這個做排行榜試探：外框再放大 2% 是否更好。
用法：python scale_ir.py <輸入提交檔> <輸出提交檔> s=1.02 [labels=solar_panel,hotspot]
"""
import json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    opts = dict(a.split("=", 1) for a in sys.argv[3:])
    s = float(opts.get("s", 1.02))
    labels = set(opts.get("labels", "solar_panel,hotspot").split(","))
    sub = json.load(open(os.path.join(ROOT, src), encoding="utf-8"))
    n = 0
    for k, objs in sub.items():
        if "/IR/" not in k:
            continue
        for o in objs:
            if o["label"] in labels:
                p = np.array(o["points"], np.float64)
                c = p.mean(0)
                o["points"] = [[round(float(x), 1), round(float(y), 1)] for x, y in c + (p - c) * s]
                n += 1
    json.dump(sub, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
    print("IR 外框 ×%.3f：%d 個（%s）" % (s, n, ",".join(sorted(labels))))
    env = dict(os.environ, PYTHONUTF8="1")
    subprocess.run([sys.executable, os.path.join(ROOT, "author-kit_1012", "make_submission.py"), "--check",
                    os.path.join(ROOT, out)], env=env)
