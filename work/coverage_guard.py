# -*- coding: utf-8 -*-
"""覆蓋率保護（11/21；取代各步驟的人工還原）。
任何一步結構修正後，逐張比較「改前 old / 改後 new」：沒被任何框蓋到的前景（亮度 > 12，測試圖模組外塗黑；框外擴 2 px）
若改後比改前多出 thr × 該圖面板中位面積以上 → 這張退回改前的版本（代表這一步刪掉了真的面板、只留下碎片之類）。
對所有影像一視同仁，不指定任何影像。
用法：python coverage_guard.py old=<改前> new=<改後> out=<輸出> [thr=0.3]
"""
import hashlib, json, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def uncovered(gray, objs):
    fg = cv2.morphologyEx((gray > 12).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cov = np.zeros_like(fg)
    for o in objs:
        cv2.fillPoly(cov, [np.round(np.array(o["points"])).astype(np.int32)], 1)
    cov = cv2.dilate(cov, np.ones((5, 5), np.uint8))
    return int((fg & (1 - cov)).sum())


def main(old, new, out, thr):
    A = json.load(open(os.path.join(ROOT, old), encoding="utf-8"))
    B = json.load(open(os.path.join(ROOT, new), encoding="utf-8"))
    changed = [k for k in B if A.get(k) != B[k]]
    reverted = []
    for k in changed:
        gray = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_GRAYSCALE)
        areas = [cv2.contourArea(np.array(o["points"], np.float32)) for o in A[k] if o["label"] != "crack"]
        med = float(np.median(areas)) if areas else 0.0
        d = uncovered(gray, B[k]) - uncovered(gray, A[k])
        if med > 0 and d > thr * med:
            B[k] = A[k]; reverted.append((k.split("/")[-1], round(d / med, 2)))
    path = os.path.join(ROOT, out)
    json.dump(B, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("改過 %d 張、退回 %d 張 %s → %s（SHA-256 %s）" % (len(changed), len(reverted), reverted, out,
                                                     hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["old"], o["new"], o["out"], float(o.get("thr", 0.3)))
