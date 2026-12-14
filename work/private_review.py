# -*- coding: utf-8 -*-
"""想法 C：檢查只在 Private 評分的灰階密集圖（11/5）。對最終檔自動找異常，再畫最可疑的圖目視。
旗標：面積離群（和最近 6 片中位數比 < 0.6 或 > 1.5，貼影像邊緣的不算）、矩形度 < 0.85、框之間重疊 > 10%、前景未覆蓋比例（前景 = 亮度 > 10 且面積夠大的區塊）。
用法：python private_review.py [base=FINAL_submission_quadENS3.json] [top=24]
"""
import json, os, sys, collections
import numpy as np
import cv2
from shapely.geometry import Polygon
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from build_fg_refined_submission import is_color, short_side


def P(p):
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def flags(img, v):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    Q = [P(o["points"]) for o in v]
    A = np.array([q.area for q in Q]); C = np.array([[q.centroid.x, q.centroid.y] for q in Q])
    out = collections.defaultdict(list)
    T = STRtree(Q)
    for i, q in enumerate(Q):
        xy = np.asarray(v[i]["points"], float)
        edge = xy[:, 0].min() <= 3 or xy[:, 1].min() <= 3 or xy[:, 0].max() >= img.shape[1] - 4 or xy[:, 1].max() >= img.shape[0] - 4
        nn = np.argsort(np.linalg.norm(C - C[i], axis=1))[1:7]
        la = float(np.median(A[nn])) if len(nn) else A[i]
        r = A[i] / max(la, 1e-6)
        if not edge and (r < .6 or r > 1.5):
            out["area"].append(i)
        if q.area / max(q.minimum_rotated_rectangle.area, 1e-6) < .85 and not edge:
            out["rect"].append(i)
        for j in T.query(q):
            j = int(j)
            if j > i and q.intersection(Q[j]).area > .1 * min(A[i], A[j]):
                out["overlap"].append(i); out["overlap"].append(j)
    fg = (gray > 10).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cov = np.zeros(gray.shape, np.uint8)
    for o in v:
        cv2.fillPoly(cov, [np.asarray(o["points"], np.int32)], 1)
    unc = fg & (1 - cov)
    # 未覆蓋的大區塊（≥ 0.5 片面板）才算漏抓候選
    n, lab, st, _ = cv2.connectedComponentsWithStats(unc, connectivity=4)
    med = float(np.median(A)) if len(A) else 0
    big = [tuple(st[i][:5]) for i in range(1, n) if st[i][4] >= .5 * med]
    return out, big, float(unc.sum()) / max(fg.sum(), 1)


def main(base, top):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    rows = []
    for k in sorted(S):
        if "/IR/" not in k or not S[k]:
            continue
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        if is_color(img) or short_side(S[k]) >= 40:
            continue
        fl, big, unc = flags(img, S[k])
        score = len(set(fl["area"])) + len(set(fl["rect"])) + len(set(fl["overlap"])) + 3 * len(big)
        rows.append((score, k, {a: len(set(b)) for a, b in fl.items()}, len(big), unc, img, fl, big))
    rows.sort(key=lambda r: -r[0])
    print("灰階密集圖 %d 張；有旗標 %d 張；總計：面積離群 %d、矩形度低 %d、重疊 %d、漏抓候選區塊 %d；未覆蓋前景比例中位 %.3f、最大 %.3f" % (
        len(rows), sum(r[0] > 0 for r in rows), sum(r[2].get("area", 0) for r in rows), sum(r[2].get("rect", 0) for r in rows),
        sum(r[2].get("overlap", 0) for r in rows), sum(r[3] for r in rows), np.median([r[4] for r in rows]), max(r[4] for r in rows)))
    tiles = []
    for score, k, c, nb, unc, img, fl, big in rows[:top]:
        print("  %s 分數 %3d %s 漏抓區塊 %d 未覆蓋 %.3f 面板 %d" % (k[-12:-4], score, c, nb, unc, len(S[k])))
        vis = img.copy()
        bad = set(fl["area"]) | set(fl["rect"]) | set(fl["overlap"])
        for i, o in enumerate(S[k]):
            col = (0, 0, 255) if i in bad else ((255, 0, 255) if o["label"] == "hotspot" else (0, 255, 0))
            cv2.polylines(vis, [np.asarray(o["points"], np.int32)], True, col, 1)
        for x, y, w, h, _ in big:
            cv2.rectangle(vis, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 255), 1)
        cv2.putText(vis, k[-12:-4], (4, 16), 0, .5, (0, 255, 255), 1)
        tiles.append(vis)
    os.makedirs(os.path.join(HERE, "tools"), exist_ok=True)
    for s in range(0, len(tiles), 6):
        part = tiles[s:s + 6]
        while len(part) < 6:
            part.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(part[:3]), np.hstack(part[3:])])
        cv2.imencode(".jpg", sheet)[1].tofile(os.path.join(HERE, "tools", "private_review_%d.jpg" % (s // 6)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_quadENS3.json"), int(o.get("top", 24)))
