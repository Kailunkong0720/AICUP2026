# -*- coding: utf-8 -*-
"""把「一片面板被切成兩塊互補碎片」的 solar_panel 外框合併回一整片矩形（10/29）。
artifact_fix.py 已刪掉落在正常面板內的殘骸；剩下的低矩形度外框多是一片面板被前景裁切（overlap=nearest 分割重疊偵測）
切成楔形 + D 形兩塊，各自都不被覆蓋一半以上 → 不能刪，要合併。
規則（只動 solar_panel）：
  候選 X：矩形度 < 0.85、不貼影像邊緣
  夥伴 Y：和 X 相鄰（距離 < 2 px）的 solar_panel，矩形度 < 0.9 或面積 < 0.8 × 局部面板面積
  合併 U = X ∪ Y（可多塊），R = U 的最小外接矩形；需 U / R ≥ 0.85、R 面積在局部面板面積 0.8～1.25 倍、
  R 長寬比和局部面板長寬比差 < 25%（局部面板 = 最近 6 個矩形度 ≥ 0.9 的鄰居的中位數）→ X、Y 換成 R
用法：python merge_fix.py [base=FINAL_submission_artifix.json] [out=submission_TC_mergefix.json] [sheet=1]
"""
import json, os, sys, hashlib, collections
import numpy as np
import cv2
from shapely.geometry import Polygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def P(p):
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def rect_of(q):
    return q.area / max(q.minimum_rotated_rectangle.area, 1e-6)


def aspect(q):
    (_, _), (w, h), _ = cv2.minAreaRect(np.asarray(q.minimum_rotated_rectangle.exterior.coords[:-1], np.float32))
    return max(w, h) / max(min(w, h), 1e-6)


def merge_image(v, W, H):
    Q = [P(o["points"]) for o in v]
    sp = [i for i, o in enumerate(v) if o["label"] == "solar_panel"]
    good = [i for i in sp if rect_of(Q[i]) >= 0.9]
    if len(good) < 4:
        return v, []
    gc = np.array([[Q[i].centroid.x, Q[i].centroid.y] for i in good])
    used, out_add, changes = set(), [], []
    for i in sp:
        if i in used:
            continue
        q = Q[i]
        xy = np.asarray(q.exterior.coords) if q.geom_type == "Polygon" else np.zeros((1, 2))
        if rect_of(q) >= 0.85 or xy[:, 0].min() <= 3 or xy[:, 1].min() <= 3 or xy[:, 0].max() >= W - 4 or xy[:, 1].max() >= H - 4:
            continue
        nn = np.argsort(np.linalg.norm(gc - [q.centroid.x, q.centroid.y], axis=1))[:6]
        loc_a = float(np.median([Q[good[n]].area for n in nn])); loc_ar = float(np.median([aspect(Q[good[n]]) for n in nn]))
        partners = [j for j in sp if j != i and j not in used and Q[j].distance(q) < 2 and
                    (rect_of(Q[j]) < 0.9 or Q[j].area < 0.8 * loc_a)]
        if not partners:
            continue
        U = unary_union([q] + [Q[j] for j in partners])
        R = U.minimum_rotated_rectangle
        if U.area / max(R.area, 1e-6) < 0.85 or not (0.8 * loc_a <= R.area <= 1.25 * loc_a) or abs(aspect(R) - loc_ar) > 0.25 * loc_ar:
            continue
        used.update([i] + partners)
        out_add.append([[round(x, 1), round(y, 1)] for x, y in list(R.exterior.coords)[:-1]])
        changes.append((i, partners))
    new = [o for k, o in enumerate(v) if k not in used] + [{"label": "solar_panel", "points": p} for p in out_add]
    # 孤立小碎片（< 同圖中位數 0.25 倍、不貼影像邊緣）：陣列間的設備小盒、細縫、邊緣 D 形殘骸 → 刪除
    A = np.array([P(o["points"]).area for o in new]); med = float(np.median(A)) if len(A) else 0
    frag = []
    for k, o in enumerate(new):
        if o["label"] != "solar_panel" or not med or A[k] >= 0.25 * med:
            continue
        xy = np.asarray(o["points"], np.float64)
        if xy[:, 0].min() > 3 and xy[:, 1].min() > 3 and xy[:, 0].max() < W - 4 and xy[:, 1].max() < H - 4:
            frag.append(k)
    if frag:
        new = [o for k, o in enumerate(new) if k not in set(frag)]
        changes += [("frag", [])] * len(frag)
    return (new, changes) if changes else (v, [])


def main(base, out, sheet):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    B = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cnt = collections.Counter(); allch = []
    for k in sorted(S):
        W, H = (1920, 1080) if "/EO/" in k else (640, 512)
        new, ch = merge_image(S[k], W, H)
        if ch:
            S[k] = new
            for i, ps in ch:
                cnt[(k.split("/")[1], "frag" if i == "frag" else "merge")] += 1
            allch += [(k, i, ps) for i, ps in ch if i != "frag"]
    for o in [o for v in S.values() for o in v]:
        assert o["label"] in ("solar_panel", "hotspot", "crack") and len(o["points"]) >= 3
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("合併 %d 處、統計 %s → %s（SHA-256 %s）" % (len(allch), dict(cnt), out,
          hashlib.sha256(open(path, "rb").read()).hexdigest().upper()[:16]))
    if sheet and allch:
        tiles = []
        for k, i, ps in allch[:32]:
            img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
            pts = np.vstack([np.array(B[k][j]["points"]) for j in [i] + ps]).astype(np.float32)
            x0, y0 = pts.min(0); x1, y1 = pts.max(0); w_, h_ = x1 - x0, y1 - y0
            X0, Y0 = int(max(0, x0 - 0.8 * w_)), int(max(0, y0 - 0.8 * h_)); X1, Y1 = int(min(img.shape[1], x1 + 0.8 * w_)), int(min(img.shape[0], y1 + 0.8 * h_))
            a = img[Y0:Y1, X0:X1].copy(); b = a.copy()
            for o in B[k]:
                cv2.polylines(a, [(np.array(o["points"]) - [X0, Y0]).astype(np.int32)], True, (0, 255, 0), 1)
            for j in [i] + ps:
                cv2.polylines(a, [(np.array(B[k][j]["points"]) - [X0, Y0]).astype(np.int32)], True, (0, 0, 255), 2)
            for o in S[k]:
                isnew = not any(o["points"] == x["points"] for x in B[k])
                cv2.polylines(b, [(np.array(o["points"]) - [X0, Y0]).astype(np.int32)], True, (255, 0, 255) if isnew else (0, 255, 0), 2 if isnew else 1)
            t = np.hstack([cv2.resize(a, (150, 150)), cv2.resize(b, (150, 150))])
            cv2.putText(t, "%s %s" % (k[-12:-4], k.split("/")[1]), (2, 145), 0, 0.4, (0, 255, 255), 1); tiles.append(t)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imencode(".jpg", np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))[1].tofile(
            os.path.join(HERE, "tools", "merge_fix.jpg"))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_artifix.json"), o.get("out", "submission_TC_mergefix.json"), o.get("sheet", "1") == "1")
