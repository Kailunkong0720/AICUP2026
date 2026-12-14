# -*- coding: utf-8 -*-
"""12/2 主線：彩色「改標籤後外框沿用另一類校準」的幾何修正。全自動、不讀已知集。
背景：彩色外框最後一步是分類別校準（repro 第 24 步：solar dw +0.24 dh +0.48 dy −0.08；hotspot dw +0.08 dh +0.43 dy −0.08，
      hotspot 和 solar 各自評分，排行榜量到兩類最佳寬高不同）。之後所有選片 / 刪片都只改標籤、沿用原外框：
  • solar → hotspot（dt / CX / 方框 / PU / 監督 / 校準加片）：外框是 solar 校準 → 應再 dw −0.16、dh −0.05
  • hotspot → solar（PU / LLP / 分組刪片）：外框是 hotspot 校準 → 應再 dw +0.16、dh +0.05
判定：和 submission_AUTO_OBBT_EOP_FF26LIS.json（校準後、選片前的基準）逐點相同的外框，在最終檔換了類別者。
用法：python class_geom_fix.py base=<提交檔> out=<輸出> [hot=1] [sol=1] [scale=1.0]
  hot=0 / sol=0 只修一類；scale 把修正量等比放大縮小（探測用）。
"""
import hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from edge_bias import shift_edges

DW, DH = 0.16, 0.05


def main(base, out, hot=True, sol=True, scale=1.0):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    B = json.load(open(os.path.join(ROOT, "submission_AUTO_OBBT_EOP_FF26LIS.json"), encoding="utf-8"))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    col = sorted(k for k, v in d.items() if any(o.get("color") for o in v))
    nh = ns = 0
    for k in col:
        bl = {tuple(map(tuple, o["points"])): o["label"] for o in B.get(k, [])}
        new = []
        for o in S[k]:
            t = tuple(map(tuple, o["points"])); was = bl.get(t)
            dw = dh = None
            if hot and o["label"] == "hotspot" and was == "solar_panel":
                dw, dh = -DW * scale, -DH * scale; nh += 1
            elif sol and o["label"] == "solar_panel" and was == "hotspot":
                dw, dh = DW * scale, DH * scale; ns += 1
            if dw is None:
                new.append(o); continue
            p = shift_edges(o["points"], -dw / 2, dw / 2, -dh / 2, dh / 2)
            p = [[round(float(np.clip(x, 0, 640)), 2), round(float(np.clip(y, 0, 512)), 2)] for x, y in p]
            new.append(dict(o, points=p))
        S[k] = new
    path = os.path.join(ROOT, out); assert not os.path.exists(path), "檔名已存在"
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("hotspot（原 solar 幾何）修 %d、solar（原 hotspot 幾何）修 %d；scale %.2f → %s（SHA-256 %s）" % (nh, ns, scale, out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["out"], o.get("hot", "1") == "1", o.get("sol", "1") == "1", float(o.get("scale", 1.0)))
