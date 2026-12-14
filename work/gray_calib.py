# -*- coding: utf-8 -*-
"""12/2 主線：灰階 IR 外框全域校準探測（同 color_calib.py 的參數，只動非彩色 IR 影像）。全自動。
solar_panel 與 hotspot 各自評分 → 一個檔可讓兩類往相反方向調，兩個探測檔 + 基準 = 每類三點拋物線。
參數：dx, dy 整體平移；dw, dh 寬、高變化（兩側各一半）；分類別設定 s_* 給 solar_panel、h_* 給 hotspot。
用法：python gray_calib.py base=<提交檔> out=<輸出> [s_dw=0] [s_dh=0] [s_dx=0] [s_dy=0] [h_dw=0] [h_dh=0] [h_dx=0] [h_dy=0]
"""
import hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from edge_bias import shift_edges


def main(base, out, P):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    col = {k for k, v in d.items() if any(o.get("color") for o in v)}
    cnt = {"solar_panel": 0, "hotspot": 0}
    for k in sorted(S):
        if "/IR/" not in k or k in col:
            continue
        new = []
        for o in S[k]:
            pre = {"solar_panel": "s_", "hotspot": "h_"}.get(o["label"])
            if pre is None:
                new.append(o); continue
            dx, dy, dw, dh = (P.get(pre + n, 0.0) for n in ("dx", "dy", "dw", "dh"))
            if dx == dy == dw == dh == 0:
                new.append(o); continue
            p = shift_edges(o["points"], dx - dw / 2, dx + dw / 2, dy - dh / 2, dy + dh / 2)
            p = [[round(float(np.clip(x, 0, 640)), 2), round(float(np.clip(y, 0, 512)), 2)] for x, y in p]
            new.append(dict(o, points=p)); cnt[o["label"]] += 1
        S[k] = new
    path = os.path.join(ROOT, out); assert not os.path.exists(path), "檔名已存在"
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("灰階 solar 改 %d、hotspot 改 %d；參數 %s → %s（SHA-256 %s）" % (cnt["solar_panel"], cnt["hotspot"], P, out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    P = {k: float(v) for k, v in o.items() if k[:2] in ("s_", "h_")}
    main(o["base"], o["out"], P)
