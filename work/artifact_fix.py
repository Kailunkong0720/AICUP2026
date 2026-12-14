# -*- coding: utf-8 -*-
"""刪除 solar_panel 外框殘骸（10/29）。
測試檔中有前景裁切把碎片偵測變成半圓 / 三角 / 楔形 / 月牙形的小框，落在正常面板裡面（重複框）：
官方規則下它們對不到任何 GT（或被判重複記 0），卻計入 solar_panel 分母 → 刪掉只會加分。
規則（只動 solar_panel；hotspot / crack 不動）：
  (a) 面積 ≤ 同圖中位數 0.6 倍，且 ≥ 70% 落在某個「正常大小」（中位數 0.7～1.4 倍）的同類框內
  (b) 矩形度（面積 / 最小外接矩形）< 0.75、面積 ≤ 中位數，且 ≥ 50% 被其他框覆蓋
驗證：104 張留出驗證圖（dedup_val.py）EO / IR 各 1 例，刪後 TIoU 小幅上升；測試集刪除者全部抽樣目視為殘骸。
用法：python artifact_fix.py [base=FINAL_submission_irgrid.json] [out=submission_TC_artifix.json] [sheet=1]
"""
import json, os, sys, hashlib, collections
import numpy as np
import cv2
from shapely.geometry import Polygon
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def P(p):
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def artifacts(v):
    Q = [P(o["points"]) for o in v]
    if len(Q) < 3:
        return set(), {}
    A = np.array([q.area for q in Q]); med = float(np.median(A)); T = STRtree(Q)
    drop, why = set(), {}
    for i, o in enumerate(v):
        if o["label"] != "solar_panel" or A[i] <= 0:
            continue
        nb = [int(j) for j in T.query(Q[i]) if int(j) != i and int(j) not in drop]
        inter = {j: Q[i].intersection(Q[j]).area for j in nb}
        if A[i] <= 0.6 * med and any(inter[j] >= 0.7 * A[i] and 0.7 * med <= A[j] <= 1.4 * med for j in nb):
            drop.add(i); why[i] = "a"; continue
        rect = A[i] / max(Q[i].minimum_rotated_rectangle.area, 1e-6)
        if rect < 0.75 and A[i] <= med and sum(inter.values()) >= 0.5 * A[i]:
            drop.add(i); why[i] = "b"; continue
        if RULE_C and rect < 0.9 and A[i] <= 1.5 * med:
            from shapely.ops import unary_union
            others = [Q[j] for j in nb if inter[j] > 0]
            if others and Q[i].intersection(unary_union(others)).area >= 0.5 * A[i]:
                drop.add(i); why[i] = "c"
    return drop, why


RULE_C = os.environ.get("ARTI_C", "1") == "1"


def main(base, out, sheet):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cnt = collections.Counter(); ex = []
    for k in sorted(S):
        drop, why = artifacts(S[k])
        for i in sorted(drop):
            cnt[(k.split("/")[1], why[i])] += 1
            ex.append((k, i, why[i]))
        if drop:
            S[k] = [o for i, o in enumerate(S[k]) if i not in drop]
    for o in [o for v in S.values() for o in v]:
        assert o["label"] in ("solar_panel", "hotspot", "crack") and len(o["points"]) >= 3
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("刪除殘骸 %d 個：%s → %s（SHA-256 %s）" % (len(ex), dict(cnt), out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()[:16]))
    if sheet:
        B = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
        tiles = []
        for k, i, w in [e for e in ex if e[2] == "c"][:24] + [e for e in ex if e[2] == "b"][:8]:
            img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
            p = np.array(B[k][i]["points"], np.float32); x0, y0 = p.min(0); x1, y1 = p.max(0)
            w_, h_ = max(x1 - x0, 20), max(y1 - y0, 20)
            X0, Y0 = int(max(0, x0 - 1.2 * w_)), int(max(0, y0 - 1.2 * h_)); X1, Y1 = int(min(img.shape[1], x1 + 1.2 * w_)), int(min(img.shape[0], y1 + 1.2 * h_))
            c = img[Y0:Y1, X0:X1].copy()
            for o in B[k]:
                cv2.polylines(c, [(np.array(o["points"]) - [X0, Y0]).astype(np.int32)], True, (0, 255, 0), 1)
            cv2.polylines(c, [(p - [X0, Y0]).astype(np.int32)], True, (0, 0, 255), 2)
            c = cv2.resize(c, (180, 180)); cv2.putText(c, "%s %s %s" % (k[-12:-4], k.split("/")[1], w), (2, 175), 0, 0.4, (0, 255, 255), 1)
            tiles.append(c)
        while len(tiles) % 8:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imencode(".jpg", np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))[1].tofile(
            os.path.join(HERE, "tools", "artifact_removed.jpg"))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_irgrid.json"), o.get("out", "submission_TC_artifix.json"), o.get("sheet", "1") == "1")
