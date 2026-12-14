# -*- coding: utf-8 -*-
"""12/1 主線：小方框第 2 版 —— 模板比對（提高召回）。全自動，不讀排行榜已知集。
1. 模板 = 第 1 版高信心方框（sq_marker_hits_f.json，45 個）灰階裁切 21×21（依框大小縮放到 s=9）後平均
2. 每張彩色測試圖：灰階做 TM_CCOEFF_NORMED，尺度 s = 7, 8, 9, 10, 11（模板縮放），取最大；NMS 6 px
3. 面板分數 = 面板內最高 NCC → work/sq_tmpl_scores.json（{影像: {面板序號: NCC}}）、work/sq_tmpl_hits.json
用法：python sq_tmpl.py
"""
import json, os
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
R = 10   # 模板半徑（s=9 時）


def gray(k):
    im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)


def build_template():
    H = json.load(open(os.path.join(HERE, "sq_marker_hits_f.json")))
    acc = []
    for k, hs in H.items():
        if not hs:
            continue
        g = gray(k); p = cv2.copyMakeBorder(g, 40, 40, 40, 40, cv2.BORDER_CONSTANT)
        for cx, cy, w, _, sc in hs:
            f = 9.0 / w; half = int(round(R / f)) + 1
            c = p[int(cy) + 40 - half:int(cy) + 40 + half + 1, int(cx) + 40 - half:int(cx) + 40 + half + 1]
            c = cv2.resize(c, (2 * R + 1, 2 * R + 1), interpolation=cv2.INTER_LINEAR)
            acc.append((c - c.mean()) / (c.std() + 1e-6))
    T = np.mean(acc, 0).astype(np.float32)
    np.save(os.path.join(HERE, "sq_template.npy"), T)
    cv2.imwrite(os.path.join(HERE, "runs", "sq_template.png"), cv2.resize(cv2.normalize(T, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), (210, 210), interpolation=cv2.INTER_NEAREST))
    return T, len(acc)


def main():
    import color_base
    d, keys, sel, by = color_base.load()
    T, n = build_template(); print("模板由 %d 個方框平均" % n, flush=True)
    hits, scores = {}, {}
    for k in sorted(by):
        g = gray(k); best = np.full(g.shape, -1.0, np.float32)
        for s in (7, 8, 9, 10, 11):
            sz = int(round((2 * R + 1) * s / 9.0)) | 1
            t = cv2.resize(T, (sz, sz), interpolation=cv2.INTER_LINEAR)
            r = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
            pad = sz // 2
            rr = np.full(g.shape, -1.0, np.float32); rr[pad:pad + r.shape[0], pad:pad + r.shape[1]] = r
            best = np.maximum(best, rr)
        loc = (best >= 0.45) & (best == cv2.dilate(best, np.ones((7, 7), np.uint8)))
        pts = sorted([(float(best[y, x]), int(x), int(y)) for y, x in zip(*np.where(loc))], reverse=True)
        hits[k] = [[x, y, round(v, 3)] for v, x, y in pts]
        res = {}
        for j in by[k]:
            poly = np.asarray(sel[k][j]["points"], np.float32)
            v = [h[2] for h in hits[k] if cv2.pointPolygonTest(poly, (float(h[0]), float(h[1])), False) >= 0]
            res[str(j)] = max(v) if v else 0.0
        scores[k] = res
    json.dump(hits, open(os.path.join(HERE, "sq_tmpl_hits.json"), "w"))
    json.dump(scores, open(os.path.join(HERE, "sq_tmpl_scores.json"), "w"))
    allv = np.array([v for k in scores for v in scores[k].values()])
    print("面板 NCC ≥ .5 / .6 / .7 / .8：%d / %d / %d / %d" % tuple((allv >= t).sum() for t in (0.5, 0.6, 0.7, 0.8)), flush=True)


if __name__ == "__main__":
    main()
