# -*- coding: utf-8 -*-
"""EO 結構錯誤稽核（11/7）。EO 修補讓 solar +0.00069，比外框校準有效得多，所以再找還沒修到的結構錯誤：
沒框到的前景、框在黑區、形狀不規則、和鄰片尺寸差很多、互相重疊。只統計和畫圖，不改任何繳交檔。
用法：python eo_audit.py [base=submission_TC_colqP3.json] [n=24] [out=資料夾]  → eo_audit.json、eo_audit_<i>.jpg
"""
import collections, json, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from close_repair import P, rectness


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def audit(img, objs):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); H, W = gray.shape
    fg = (gray > 10).astype(np.uint8)
    Q = [P(o["points"]) for o in objs]; A = np.array([q.area for q in Q])
    C = np.array([[q.centroid.x, q.centroid.y] for q in Q])
    iss = collections.defaultdict(list)
    med = float(np.median(A))
    cov = np.zeros((H, W), np.uint8)
    for o in objs:
        cv2.fillPoly(cov, [np.round(np.asarray(o["points"])).astype(np.int32)], 1)
    free = cv2.morphologyEx(fg & (1 - cv2.dilate(cov, np.ones((3, 3), np.uint8))), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m, lab, st, _ = cv2.connectedComponentsWithStats(free, 4)
    for c in range(1, m):
        if st[c, cv2.CC_STAT_AREA] >= .35 * med:
            iss["hole"].append([int(x) for x in st[c][:5]])
    for i, (o, q) in enumerate(zip(objs, Q)):
        one = np.zeros((H, W), np.uint8); cv2.fillPoly(one, [np.round(np.asarray(o["points"])).astype(np.int32)], 1)
        a = int(one.sum())
        if a and (one & (1 - fg)).sum() / a > .2:
            iss["on_black"].append(i)
        if rectness(q) < .9:
            iss["irregular"].append(i)
        d = np.linalg.norm(C - C[i], axis=1); nn = np.argsort(d)[1:7]
        if len(nn) >= 3:
            r = A[i] / max(np.median(A[nn]), 1e-6)
            x0, y0, x1, y1 = q.bounds
            edge = x0 <= 3 or y0 <= 3 or x1 >= W - 3 or y1 >= H - 3
            if r > 1.4 or (r < .6 and not edge):
                iss["size"].append(i)
        for j in range(i + 1, len(Q)):
            if q.intersects(Q[j]):
                x = q.intersection(Q[j]).area
                if x > .05 * min(A[i], A[j]):
                    iss["overlap"].append(i); iss["overlap"].append(j)
    return {k: v for k, v in iss.items()}


def main(base, n, out):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    res = {}; tot = collections.Counter(); imgs = 0
    for k in sorted(S):
        if "/EO/" not in k or len(S[k]) < 4:
            continue
        img = imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        r = audit(img, S[k]); imgs += 1
        if r:
            res[k] = r
            for t, v in r.items():
                tot[t] += len(set(map(str, v)))
    json.dump(res, open(os.path.join(HERE, "eo_audit.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("EO %d 張，有問題 %d 張；問題數 %s" % (imgs, len(res), dict(tot)), flush=True)
    score = lambda r: 3 * len(r.get("hole", [])) + len(set(r.get("on_black", []))) + len(set(r.get("irregular", []))) + len(set(r.get("size", []))) + .5 * len(set(r.get("overlap", [])))
    rank = sorted(res, key=lambda k: -score(res[k]))
    print("排名前面：", [(k[-12:-4], {a: len(set(map(str, b))) for a, b in res[k].items()}) for k in rank[:30]], flush=True)
    col = {"on_black": (0, 0, 255), "irregular": (255, 0, 255), "size": (0, 165, 255), "overlap": (0, 255, 255)}
    for s in range(0, min(n, len(rank)), 6):
        tiles = []
        for k in rank[s:s + 6]:
            I = imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))).copy()
            for o in S[k]:
                cv2.polylines(I, [np.round(np.asarray(o["points"])).astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA)
            for t, c in col.items():
                for i in set(res[k].get(t, [])):
                    cv2.polylines(I, [np.round(np.asarray(S[k][i]["points"])).astype(np.int32)], True, c, 3, cv2.LINE_AA)
            for x, y, w, h, _ in res[k].get("hole", []):
                cv2.rectangle(I, (x, y), (x + w, y + h), (255, 128, 0), 3)
            cv2.putText(I, k[-12:-4], (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3)
            tiles.append(cv2.resize(I, (960, 540), interpolation=cv2.INTER_AREA))
        while len(tiles) < 6:
            tiles.append(np.zeros((540, 960, 3), np.uint8))
        sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:6])])
        cv2.imwrite(os.path.join(out, "eo_audit_%d.jpg" % (s // 6)), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "submission_TC_colqP3.json"), int(o.get("n", 24)), o.get("out", HERE))
