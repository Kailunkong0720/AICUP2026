# -*- coding: utf-8 -*-
"""12/4 主線：面板「和同圖其他面板比」的上下文特徵（全自動、決定性）。
發現（12/4 實測三組加片）：真比例 .94 的 ADD10 z_img 1.03±.32、.55 的段 B .37、.15 的段 A .12 →
GT hotspot 是「整片比同圖面板熱」，CNN 單片裁切看不到鄰居，會把局部尖峰 / 整張偏暖圖裡的普通面板判高。
特徵（灰階亮度 = 彩色色盤的溫度近似）：
  mean, p95, p99, spike = p99 − mean,
  z_img  = (mean − 同圖其他面板 mean 的中位) / 同圖其他面板 mean 的標準差
  rk_img = 同圖面板 mean 的百分位（0–1）
  z_nb   = 和最近 6 片面板（形心距離）比的 z
輸出 work/ctx_feats.json：{影像: {j: [mean, p95, p99, spike, z_img, rk_img, z_nb]}}
用法：python ctx_feats.py
"""
import json, os
import numpy as np, cv2
import color_base
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def main():
    d, keys, sel, by = color_base.load(); out = {}
    for k in sorted(by):
        g = cv2.cvtColor(cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1), cv2.COLOR_BGR2GRAY).astype(np.float32)
        js = by[k]; st = {}; cen = {}
        for j in js:
            p = np.round(np.array(sel[k][j]["points"])).astype(np.int32); m = np.zeros(g.shape, np.uint8); cv2.fillPoly(m, [p], 1)
            v = g[m > 0]
            if v.size == 0: v = np.array([0.0])
            st[j] = (v.mean(), np.percentile(v, 95), np.percentile(v, 99)); cen[j] = p.mean(0)
        means = np.array([st[j][0] for j in js]); C = np.array([cen[j] for j in js])
        out[k] = {}
        for n, j in enumerate(js):
            oth = np.delete(means, n)
            z = (means[n] - np.median(oth)) / (oth.std() + 1e-6) if len(oth) > 1 else 0.0
            rk = (means < means[n]).mean()
            dist = np.linalg.norm(C - C[n], axis=1); dist[n] = np.inf; nb = np.argsort(dist)[:6]; nb = nb[np.isfinite(dist[nb])]
            znb = (means[n] - means[nb].mean()) / (means[nb].std() + 3.0) if len(nb) else 0.0
            m, p95, p99 = st[j]
            out[k][str(j)] = [round(float(v), 4) for v in (m, p95, p99, p99 - m, z, rk, znb)]
    json.dump(out, open(os.path.join(HERE, "ctx_feats.json"), "w")); print("→ work/ctx_feats.json（%d 張圖、%d 片）" % (len(out), sum(len(v) for v in out.values())))


if __name__ == "__main__":
    main()
