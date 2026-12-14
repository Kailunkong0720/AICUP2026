# -*- coding: utf-8 -*-
"""彩色 hotspot：「大範圍暖區」vs「小亮點」特徵（11/26）。
動機（目視診斷，已知集只評估）：我們漏掉的已知真（名次 901–1400）多是整片偏白或橢圓形的大範圍暖區；
我們誤選的已知假多是面板邊緣 / 角落的小白點（接線盒、夾具）→ 灰階訓練的判斷者偏好小亮點，彩色標註者看大範圍異常。
特徵（彩色先 ir_color.normalize_ir 轉灰階溫度代理 G；全部和同圖其他面板比，不看答案）：
  base_loc = 最近 8 片面板的平均溫度中位數；spread = 同圖面板平均溫度 IQR（色階尺度）
  lf_max  = 低頻圖（高斯 σ = 0.15 × 面板短邊）在面板內 90 百分位 − base_loc，除以 spread
  lf_area = 低頻圖 > base_loc + 0.5·spread 的面板內像素比例
  mean_z  = (面板平均 − base_loc) / spread
  dot     = 面板內 max(G − 小高斯 σ=2) / spread（小亮點強度）
  dot_edge= 同上但只在離面板邊緣 15% 以內
  blob_minus_dot = lf_max − dot
輸出 work/blob_feats.json：{影像: {面板序號: {特徵: 值}}}（面板 = preds_test_selTC_consq_best.json 的彩色面板）
用法：python blob_feats.py
"""
import json, os, sys
import numpy as np
import cv2
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    import syn_eval as SE
    C_, d, keys, sel, by, KT, KF = SE.known()
    out = {}
    for k in sorted(by):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        G = cv2.cvtColor(normalize_ir(img), cv2.COLOR_BGR2GRAY).astype(np.float32)
        js = by[k]
        polys = [np.array(sel[k][j]["points"], np.float32) for j in js]
        masks, means, cents, short = [], [], [], []
        for p in polys:
            m = np.zeros(G.shape, np.uint8); cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
            masks.append(m.astype(bool)); v = G[masks[-1]]
            means.append(float(v.mean()) if v.size else 0.0); cents.append(p.mean(0))
            r = cv2.minAreaRect(p); short.append(max(min(r[1]), 4.0))
        means = np.array(means); cents = np.array(cents)
        spread = max(float(np.subtract(*np.percentile(means, [75, 25]))), 4.0)
        sw = float(np.median(short))
        L = cv2.GaussianBlur(G, (0, 0), 0.15 * sw)
        D = G - cv2.GaussianBlur(G, (0, 0), 2.0)
        res = {}
        for n, j in enumerate(js):
            dd = np.linalg.norm(cents - cents[n], axis=1); nb = np.argsort(dd)[1:9]
            base = float(np.median(means[nb])) if len(nb) else float(np.median(means))
            m = masks[n]
            if m.sum() < 10:
                res[str(j)] = None; continue
            # 邊緣帶：面板遮罩侵蝕 15% 短邊後的差集
            er = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, int(0.15 * short[n] / 2)))
            edge = m & ~er.astype(bool)
            lv = L[m]
            res[str(j)] = dict(
                lf_max=round((float(np.percentile(lv, 90)) - base) / spread, 4),
                lf_area=round(float((lv > base + 0.5 * spread).mean()), 4),
                mean_z=round((means[n] - base) / spread, 4),
                dot=round(float(D[m].max()) / spread, 4),
                dot_edge=round(float(D[edge].max()) / spread if edge.any() else 0.0, 4),
                blob_minus_dot=round((float(np.percentile(lv, 90)) - base) / spread - float(D[m].max()) / spread, 4))
        out[k] = res
    json.dump(out, open(os.path.join(HERE, "blob_feats.json"), "w"))
    print("影像 %d、面板 %d → blob_feats.json" % (len(out), sum(len(v) for v in out.values())))


if __name__ == "__main__":
    main()
