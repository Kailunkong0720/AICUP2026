# -*- coding: utf-8 -*-
"""找沒被任何框蓋到的面板（11/18；D 補格子漏框只靠「鄰居 ± 一格」，鄰居不正常或在陣列邊緣就找不到）。
測試圖模組以外塗黑 → 前景 = 亮度 > 12 的像素。前景減去所有預測框（略為外擴 2 px 吃掉縫線）→ 連通塊；
面積 ≥ 0.5 倍同圖中位面板、而且最小外接矩形填滿 ≥ 70%（是方塊不是細縫）的連通塊列為候選。
只讀不改；輸出 uncovered_scan.json（候選的最小外接矩形、面積比、是否碰影像邊）。
用法：python uncovered_scan.py [file=submission_ABCD_holes.json]
"""
import collections, json, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(fn):
    S = json.load(open(os.path.join(ROOT, fn), encoding="utf-8"))
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    out = []; cnt = collections.Counter()
    for k, objs in sorted(S.items()):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_GRAYSCALE)
        H, W = img.shape
        fg = (img > 12).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cov = np.zeros_like(fg)
        areas = []
        for o in objs:
            p = np.round(np.array(o["points"])).astype(np.int32)
            cv2.fillPoly(cov, [p], 1)
            if o["label"] != "crack":
                areas.append(cv2.contourArea(p.astype(np.float32)))
        if not areas:
            continue
        cov = cv2.dilate(cov, np.ones((5, 5), np.uint8))
        med = float(np.median(areas))
        un = (fg & (1 - cov)).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(un, 8)
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA]
            if a < 0.5 * med:
                continue
            ys, xs = np.where(lab == i)
            pts = np.stack([xs, ys], 1).astype(np.float32)
            rect = cv2.minAreaRect(pts)
            ra = rect[1][0] * rect[1][1]
            fill = a / max(ra, 1)
            if fill < 0.7:
                continue
            x, y, w, h = stats[i, :4]
            edge = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
            out.append(dict(key=k, kind=kinds[k], ratio=round(a / med, 2), fill=round(float(fill), 2), edge=bool(edge),
                            rect=cv2.boxPoints(rect).round(1).tolist()))
            cnt[(kinds[k], "edge" if edge else "inner")] += 1
    for kk in sorted(cnt):
        print(kk, cnt[kk])
    json.dump(out, open(os.path.join(HERE, "uncovered_scan.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("file", "submission_ABCD_holes.json"))
