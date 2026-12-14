# -*- coding: utf-8 -*-
"""彩色 hotspot：從自動色階反推「相對溫差」（11/26，物理假設）。
假設：彩色熱像每張圖把 [Tmin, Tmax] 線性拉滿色階（normalize_ir 後的灰階 G 0–255 ≈ 色階位置）。
  若同一趟飛行正常面板溫度 Tn 與最冷處 Tmin 的差 c 大致固定，則 R = Tmax − Tmin ≈ 255·c / (G_n − G_0)，
  某片的溫差 ΔT = (G_x − G_n) / 255 · R ≈ c · (G_x − G_n) / (G_n − G_0)
  → 「色階位置差 ÷ 正常面板高於最冷處的距離」才是跨影像可比的溫差；現有特徵多用同圖分散度（IQR）或深度特徵。
  若標註依實際溫差（例如 ΔT ≥ 門檻），沒有強熱點的圖會把一般面板拉成白熱（看起來熱、其實不是）。
特徵（每片面板；G_n = 同圖面板中位數的中位數；G_0 = 同圖非黑像素 1 百分位；base = 最近 8 片平均的中位數）：
  dt_peak  = (p98 − G_n) / (G_n − G_0)
  dt_mean  = (mean − G_n) / (G_n − G_0)
  dt_peakl = (p98 − base) / (base − G_0)      （對鄰居）
  img_gn   = (G_n − G_0) / (255 − G_0)         （影像層級：正常面板在色階上的高度；高 = 沒有強熱點）
輸出 work/dt_feats.json、work/dt_dt_peak_scores.json（{影像: {面板序號: dt_peak}}）
用法：python dt_feats.py
"""
import json, os
import numpy as np
import cv2
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    import color_base
    d, keys, sel, by = color_base.load()          # 11/27：不讀已知集（重現包）
    out = {}
    for k in sorted(by):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        G = cv2.cvtColor(normalize_ir(img), cv2.COLOR_BGR2GRAY).astype(np.float32)
        nb = img.astype(np.int32).sum(2) >= 30
        g0 = float(np.percentile(G[nb], 1)) if nb.any() else 0.0
        js = by[k]; st = []
        for j in js:
            m = np.zeros(G.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(sel[k][j]["points"])).astype(np.int32)], 1)
            v = G[m.astype(bool)]
            st.append((float(np.median(v)), float(v.mean()), float(np.percentile(v, 98)), np.array(sel[k][j]["points"], float).mean(0)) if v.size else (np.nan, np.nan, np.nan, np.zeros(2)))
        med = np.array([s[0] for s in st]); mean = np.array([s[1] for s in st]); p98 = np.array([s[2] for s in st])
        cen = np.array([s[3] for s in st])
        gn = float(np.nanmedian(med)); den = max(gn - g0, 5.0)
        res = {}
        for n, j in enumerate(js):
            dd = np.linalg.norm(cen - cen[n], axis=1); nbh = np.argsort(dd)[1:9]
            base = float(np.nanmedian(mean[nbh])) if len(nbh) else gn
            res[str(j)] = dict(dt_peak=round((p98[n] - gn) / den, 4), dt_mean=round((mean[n] - gn) / den, 4),
                               dt_peakl=round((p98[n] - base) / max(base - g0, 5.0), 4), img_gn=round((gn - g0) / max(255 - g0, 5.0), 4))
        out[k] = res
    json.dump(out, open(os.path.join(HERE, "dt_feats.json"), "w"))
    # 11/27：同時輸出 add_only2 用的分數檔（原本是臨時指令產生）
    json.dump({k: {j: v["dt_peak"] for j, v in r.items()} for k, r in out.items()}, open(os.path.join(HERE, "dt_dt_peak_scores.json"), "w"))
    print("影像 %d → dt_feats.json" % len(out))


if __name__ == "__main__":
    main()
