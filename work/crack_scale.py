# -*- coding: utf-8 -*-
"""12/3 主線：EO crack 框大小探測（全自動）。crack 框沿用 EO solar 幾何，但訓練集 GT crack 框面積是同圖 solar 中位的 1.05 倍
（p10 .97、p90 1.14），而 11/14 的 EO 校準只動 solar、crack 從未校準。以每個 crack 多邊形的形心為中心等比例縮放（線性因子 f），
裁到影像內。其他物件一個位元都不動。
用法：python crack_scale.py base=<提交檔> out=<輸出> f=1.012
"""
import hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def main(base, out, f):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8")); n = 0
    for k, objs in S.items():
        for i, o in enumerate(objs):
            if o["label"] != "crack":
                continue
            p = np.asarray(o["points"], float); c = p.mean(0); q = c + (p - c) * f
            q[:, 0] = np.clip(q[:, 0], 0, 1920); q[:, 1] = np.clip(q[:, 1], 0, 1080)
            objs[i] = dict(o, points=[[round(float(x), 2), round(float(y), 2)] for x, y in q]); n += 1
    path = os.path.join(ROOT, out); assert not os.path.exists(path), "檔名已存在"
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("crack %d 個 × 線性 %.4f（面積 %.4f）→ %s（SHA-256 %s）" % (n, f, f * f, out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["out"], float(o["f"]))
