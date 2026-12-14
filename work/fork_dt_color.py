# -*- coding: utf-8 -*-
"""fork（11/27 晚）：彩色測試面板的 dt「動態範圍刻度」版本。
灰階訓練集（fork_dt_variants.py 與網格）：刻度 (G99.5 − G0)（整張圖可見動態範圍）在所有峰值百分位、三個場地都優於現行 (Gn − G0)：
  p98：AUC/AP .902/.142 → .914/.175；p99.8：.949/.256 → .965/.400；max：.950/.246 → .967/.399（F1 .401 → .527）。
物理解讀：AGC 把 [Tmin, Tmax] 線性映到 0–255，同一片的溫差 ΔT = (G − Gn)/255 · R；現行 dt 假設「正常面板高於最冷處的溫差 c」固定；
  動態範圍版假設「畫面可見範圍 R」固定（同一趟飛行、同一場地時近似成立；G0 易受單一冷物體影響，G99.5 有熱點時才接近 Tmax）。
完全照 dt_feats.py 的 G（normalize_ir 灰階）、G0（非黑 1%）、Gn（面板中位數的中位數）；只換分母，另存 p98 原刻度核對。
輸出 work/fork_dtr_<峰值>_scores.json（{影像: {面板序號: 分數}}）：p98、p99、p995、p998、max（刻度 G99.5 − G0），
  另 fork_dtb_p98_scores.json（原刻度，核對 = dt_dt_peak）。
用法：python fork_dt_color.py
"""
import json, os
import numpy as np
import cv2
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
QS = {"p98": 98, "p99": 99, "p995": 99.5, "p998": 99.8, "max": 100}


def main():
    import syn_eval as SE
    C_, d, keys, sel, by, KT, KF = SE.known()
    out = {n: {} for n in QS}; outb = {}
    for k in sorted(by):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        G = cv2.cvtColor(normalize_ir(img), cv2.COLOR_BGR2GRAY).astype(np.float32)
        nb = img.astype(np.int32).sum(2) >= 30
        gv = G[nb]
        g0 = float(np.percentile(gv, 1)) if gv.size else 0.0
        g995 = float(np.percentile(gv, 99.5)) if gv.size else 255.0
        js = by[k]; vals, meds = [], []
        for j in js:
            m = np.zeros(G.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(sel[k][j]["points"])).astype(np.int32)], 1)
            v = G[m.astype(bool)]; vals.append(v); meds.append(float(np.median(v)) if v.size else np.nan)
        gn = float(np.nanmedian(meds)); den_b = max(gn - g0, 5.0); den_r = max(g995 - g0, 5.0)
        for n in out:
            out[n][k] = {}
        outb[k] = {}
        for j, v in zip(js, vals):
            if not v.size:
                for n in out:
                    out[n][k][str(j)] = -9.0
                outb[k][str(j)] = -9.0
                continue
            for n, q in QS.items():
                out[n][k][str(j)] = round(float((np.percentile(v, q) - gn) / den_r), 4)
            outb[k][str(j)] = round(float((np.percentile(v, 98) - gn) / den_b), 4)
    ref = json.load(open(os.path.join(HERE, "dt_dt_peak_scores.json")))
    diff = max(abs(outb[k][j] - ref[k][j]) for k in ref for j in ref[k])
    print("核對原刻度 p98 vs dt_peak：最大差 %.4f" % diff)
    json.dump(outb, open(os.path.join(HERE, "fork_dtb_p98_scores.json"), "w"))
    for n, v in out.items():
        json.dump(v, open(os.path.join(HERE, "fork_dtr_%s_scores.json" % n), "w"))
    print("→ fork_dtr_{%s}_scores.json" % ",".join(out))


if __name__ == "__main__":
    main()
