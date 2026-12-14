# -*- coding: utf-8 -*-
"""兩個提交檔逐張比較（11/21：自動版 vs 人工版）：哪些影像不同、各差幾個框，並把差異畫成縮圖（只讀不改）。
「差異框」= 在一邊有、另一邊沒有 IoU ≥ 0.9 對應框的框。
用法：python compare_subs.py a=FINAL_submission_FGHIJ.json b=submission_AUTO.json [png=<資料夾>] [max=60]
"""
import collections, json, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def unmatched(X, Y):
    PX = [poly(o["points"]) for o in X]; PY = [poly(o["points"]) for o in Y]
    out = []
    for i, p in enumerate(PX):
        if p.area <= 0:
            continue
        best = max((p.intersection(q).area / p.union(q).area for q in PY if p.intersects(q)), default=0)
        if best < 0.9 or X[i]["label"] not in {Y[j]["label"] for j, q in enumerate(PY) if p.intersects(q)}:
            out.append(i)
    return out


def main(a, b, png, mx):
    A = json.load(open(os.path.join(ROOT, a), encoding="utf-8")); B = json.load(open(os.path.join(ROOT, b), encoding="utf-8"))
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    diff = [k for k in A if A[k] != B[k]]
    rows = []
    for k in diff:
        ua, ub = unmatched(A[k], B[k]), unmatched(B[k], A[k])
        if ua or ub:
            rows.append((k, ua, ub))
    cnt = collections.Counter(kinds[k] for k, _, _ in rows)
    print("不同的影像 %d 張（有實質差異 %d 張：%s）；只在 a 的框 %d、只在 b 的框 %d" % (
        len(diff), len(rows), dict(cnt), sum(len(x) for _, x, _ in rows), sum(len(y) for _, _, y in rows)))
    for k, ua, ub in rows:
        print("  %-13s %s  a 獨有 %d、b 獨有 %d" % (kinds[k], k.split("/")[-1], len(ua), len(ub)))
    if png:
        os.makedirs(png, exist_ok=True)
        tiles = []
        for k, ua, ub in rows[:mx]:
            im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
            pa = cv2.polylines(im.copy(), [np.round(np.array(A[k][i]["points"])).astype(np.int32) for i in ua], True, (0, 0, 255), 2)
            pb = cv2.polylines(im.copy(), [np.round(np.array(B[k][i]["points"])).astype(np.int32) for i in ub], True, (0, 255, 0), 2)
            for o in A[k]:
                cv2.polylines(pa, [np.round(np.array(o["points"])).astype(np.int32)], True, (255, 255, 0), 1)
            for o in B[k]:
                cv2.polylines(pb, [np.round(np.array(o["points"])).astype(np.int32)], True, (255, 255, 0), 1)
            for i in ua:
                cv2.polylines(pa, [np.round(np.array(A[k][i]["points"])).astype(np.int32)], True, (0, 0, 255), 2)
            for i in ub:
                cv2.polylines(pb, [np.round(np.array(B[k][i]["points"])).astype(np.int32)], True, (0, 255, 0), 2)
            q = np.vstack([np.array(A[k][i]["points"]) for i in ua] + [np.array(B[k][i]["points"]) for i in ub])
            x0, y0 = q.min(0); x1, y1 = q.max(0); w, h = max(x1 - x0, 60), max(y1 - y0, 60)
            X0, Y0 = int(max(0, x0 - 0.6 * w)), int(max(0, y0 - 0.6 * h))
            X1, Y1 = int(min(im.shape[1], x1 + 0.6 * w)), int(min(im.shape[0], y1 + 0.6 * h))
            pa, pb = pa[Y0:Y1, X0:X1], pb[Y0:Y1, X0:X1]
            s = 240 / max(pa.shape[:2]); sz = (max(1, int(pa.shape[1] * s)), max(1, int(pa.shape[0] * s)))
            t = np.hstack([cv2.resize(pa, sz), np.zeros((sz[1], 4, 3), np.uint8), cv2.resize(pb, sz)])
            T = np.zeros((256, 488, 3), np.uint8); T[14:14 + t.shape[0], :t.shape[1]] = t
            cv2.putText(T, "%s %s a%d b%d" % (kinds[k], k.split("/")[-1], len(ua), len(ub)), (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            tiles.append(T)
        for p in range(0, len(tiles), 12):
            page = tiles[p:p + 12]
            page += [np.zeros_like(tiles[0])] * ((3 - len(page) % 3) % 3)
            grid = np.vstack([np.hstack(page[i:i + 3]) for i in range(0, len(page), 3)])
            cv2.imwrite(os.path.join(png, "cmp_%d.jpg" % (p // 12)), grid)
        print("縮圖 → %s（%d 頁）" % (png, (len(tiles) + 11) // 12))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["a"], o["b"], o.get("png"), int(o.get("max", 60)))
