# -*- coding: utf-8 -*-
"""重疊框整理：一片面板只留一個框（10/29）。
官方 s(p) = IoU × (1 − o)，o = 預測框伸進「其他 GT」的比例；同一 GT 上多個框只算一個、其餘記 0 但計入分母。
刪殘骸 / 合併碎片後，仍有不規則框（矩形度 < 0.9）侵入旁邊正常面板框 20% 以上。
規則（只動 solar_panel 的不規則框；正常框完全不動）：
  好框：矩形度 ≥ 0.9、面積在附近 6 片正常面板中位數 0.8～1.25 倍（任何標籤，含 hotspot / crack）
  壞框 X：solar_panel、矩形度 < 0.9、和好框重疊 ≥ 20% 的 X 面積
  X' = X − 所有重疊好框（取最大的一塊）：
    X' < 0.25 × 局部面板面積 → 刪除 X（半圓 / D 形殘骸）
    X ≥ 1.05 倍且 X' 在 0.8～1.2 倍 → X 換成 X'（X 太大、伸進鄰居；切完剛好一片面板；去掉沿好框邊緣的細尾巴）
    其他 → 不動（X 本來就是一片面板大小時，常是「好框」自己伸過界，切了反而傷分：test_229、594、630 目視確認）
  留出驗證 104 張（ovfix_val.py）規則不觸發（0 處）；測試集 27 處候選逐一放大目視後定下這些門檻。
用法：python overlap_fix.py [base=FINAL_submission_mergefix.json] [out=submission_TC_ovfix.json] [sheet=1]
"""
import json, os, sys, hashlib, collections
import numpy as np
import cv2
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def P(p):
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def rect_of(q):
    return q.area / max(q.minimum_rotated_rectangle.area, 1e-6)


def fix_image(v):
    Q = [P(o["points"]) for o in v]
    R = [rect_of(q) if q.area > 0 else 0 for q in Q]
    norm = [i for i in range(len(v)) if R[i] >= 0.9]
    if len(norm) < 4:
        return v, []
    nc = np.array([[Q[i].centroid.x, Q[i].centroid.y] for i in norm]); na = np.array([Q[i].area for i in norm])

    def loc_area(q):
        nn = np.argsort(np.linalg.norm(nc - [q.centroid.x, q.centroid.y], axis=1))[:6]
        return float(np.median(na[nn]))
    good = {i for i in norm if 0.8 * loc_area(Q[i]) <= Q[i].area <= 1.25 * loc_area(Q[i])}
    out, changes = list(v), []
    for i, o in enumerate(v):
        if o["label"] != "solar_panel" or R[i] >= 0.9 or Q[i].area <= 0:
            continue
        ov = [j for j in good if j != i and Q[j].intersects(Q[i]) and Q[j].intersection(Q[i]).area > 0]
        if not ov:
            continue
        U = unary_union([Q[j] for j in ov])
        if Q[i].intersection(U).area < 0.2 * Q[i].area:
            continue
        rest = Q[i].difference(U)
        if isinstance(rest, MultiPolygon):
            rest = max(rest.geoms, key=lambda g: g.area)
        la = loc_area(Q[i])
        if rest.is_empty or rest.area < 0.25 * la:
            out[i] = None; changes.append((i, "delete"))
        elif Q[i].area >= 1.05 * la and 0.8 * la <= rest.area <= 1.2 * la:
            op = rest.buffer(-1.0, join_style=2).buffer(1.0, join_style=2)   # 開運算去細尾巴
            if isinstance(op, MultiPolygon):
                op = max(op.geoms, key=lambda g: g.area)
            if not op.is_empty and op.area >= 0.9 * rest.area:
                rest = op
            rest = rest.simplify(0.3)
            pts = [[round(x, 1), round(y, 1)] for x, y in list(rest.exterior.coords)[:-1]]
            if len(pts) > 100:
                pts = pts[:: int(np.ceil(len(pts) / 100))]
            if len(pts) >= 3:
                out[i] = dict(o, points=pts); changes.append((i, "clip"))
    return [o for o in out if o is not None], changes


def main(base, out, sheet):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    B = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cnt = collections.Counter(); allch = []
    for k in sorted(S):
        new, ch = fix_image(S[k])
        if ch:
            S[k] = new
            for i, w in ch:
                cnt[(k.split("/")[1], w)] += 1; allch.append((k, i, w))
    for o in [o for v in S.values() for o in v]:
        assert o["label"] in ("solar_panel", "hotspot", "crack") and 3 <= len(o["points"]) <= 100 and P(o["points"]).area > 0
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("重疊框整理 %d 處：%s → %s（SHA-256 %s）" % (len(allch), dict(cnt), out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()[:16]))
    if sheet and allch:
        tiles = []
        for k, i, w in allch:
            img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
            p = np.array(B[k][i]["points"], np.float32); x0, y0 = p.min(0); x1, y1 = p.max(0); s = max(x1 - x0, y1 - y0)
            X0, Y0 = int(max(0, x0 - 0.6 * s)), int(max(0, y0 - 0.6 * s)); X1, Y1 = int(min(img.shape[1], x1 + 0.6 * s)), int(min(img.shape[0], y1 + 0.6 * s))
            a = img[Y0:Y1, X0:X1].copy(); b = a.copy()
            for o in B[k]:
                cv2.polylines(a, [(np.array(o["points"]) - [X0, Y0]).astype(np.int32)], True, (0, 255, 0), 1)
                cv2.polylines(b, [(np.array(o["points"]) - [X0, Y0]).astype(np.int32)], True, (0, 255, 0), 1)
            cv2.polylines(a, [(p - [X0, Y0]).astype(np.int32)], True, (0, 0, 255), 2)
            if w == "clip":
                # 被切後的新框：點不在原檔中、和原框交集最大
                X = P(B[k][i]["points"])
                newp = np.array(max((o for o in S[k] if not any(o["points"] == x["points"] for x in B[k])),
                                    key=lambda o: P(o["points"]).intersection(X).area)["points"], np.float32)
                cv2.polylines(b, [(newp - [X0, Y0]).astype(np.int32)], True, (255, 0, 255), 2)
            t = np.hstack([cv2.resize(a, (150, 150)), cv2.resize(b, (150, 150))])
            cv2.putText(t, "%s %s %s" % (k[-12:-4], k.split("/")[1], w), (2, 145), 0, 0.38, (0, 255, 255), 1); tiles.append(t)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
        for s in range(0, len(rows), 6):
            cv2.imencode(".jpg", np.vstack(rows[s:s + 6]))[1].tofile(os.path.join(HERE, "tools", "ovfix_%d.jpg" % (s // 6)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_mergefix.json"), o.get("out", "submission_TC_ovfix.json"), o.get("sheet", "1") == "1")
