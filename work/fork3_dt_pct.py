# -*- coding: utf-8 -*-
"""[fork-3] dt_peak 的百分位版本（11/27 晚，主線交辦的系統化調整 1）。
完全照 work/dt_feats.py：G = normalize_ir 灰階；G_0 = 同圖非黑像素 1 百分位；G_n = 同圖面板中位數的中位數；den = max(G_n − G_0, 5)。
只把面板內的 98 百分位換成 q ∈ {90, 95, 99, 99.5, 100(max)}：dt_q = (p_q − G_n) / den。另存 98（核對 = 原 dt_peak）。
另外兩個「熱區大小」版本（同一套正規化，熱點面積越大越可能是真 hotspot、單一亮像素 / 接線盒小白點較小）：
  dt_a3  = 面板內 dt ≥ 0.3 的像素比例；dt_top5 = 面板內最亮 5% 像素平均的 dt
輸出 work/fork3_dt_<名稱>_scores.json（{影像: {面板序號: 分數}}，同 dt_dt_peak_scores.json）
用法：python fork3_dt_pct.py
"""
import json, os
import numpy as np
import cv2
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
QS = {"p90": 90, "p95": 95, "p98": 98, "p99": 99, "p995": 99.5, "max": 100}


def main():
    import syn_eval as SE
    C_, d, keys, sel, by, KT, KF = SE.known()
    out = {n: {} for n in list(QS) + ["a3", "top5"]}
    for k in sorted(by):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        G = cv2.cvtColor(normalize_ir(img), cv2.COLOR_BGR2GRAY).astype(np.float32)
        nb = img.astype(np.int32).sum(2) >= 30
        g0 = float(np.percentile(G[nb], 1)) if nb.any() else 0.0
        js = by[k]; vals, meds = [], []
        for j in js:
            m = np.zeros(G.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(sel[k][j]["points"])).astype(np.int32)], 1)
            v = G[m.astype(bool)]; vals.append(v); meds.append(float(np.median(v)) if v.size else np.nan)
        gn = float(np.nanmedian(meds)); den = max(gn - g0, 5.0)
        for n in out:
            out[n][k] = {}
        for j, v in zip(js, vals):
            if not v.size:
                for n in out:
                    out[n][k][str(j)] = -9.0
                continue
            dv = (v - gn) / den
            for n, q in QS.items():
                out[n][k][str(j)] = round(float((np.percentile(v, q) - gn) / den), 4)
            out["a3"][k][str(j)] = round(float((dv >= 0.3).mean()), 4)
            t = np.sort(dv)[-max(1, int(round(len(dv) * 0.05))):]
            out["top5"][k][str(j)] = round(float(t.mean()), 4)
    ref = json.load(open(os.path.join(HERE, "dt_dt_peak_scores.json")))
    diff = max(abs(out["p98"][k][j] - ref[k][j]) for k in ref for j in ref[k])
    print("核對 p98 vs 原 dt_peak：最大差 %.4f" % diff)
    for n, v in out.items():
        json.dump(v, open(os.path.join(HERE, "fork3_dt_%s_scores.json" % n), "w"))
    print("→ fork3_dt_{%s}_scores.json" % ",".join(out))


if __name__ == "__main__":
    main()
