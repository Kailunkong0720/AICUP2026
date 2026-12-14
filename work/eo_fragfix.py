# -*- coding: utf-8 -*-
"""EO 碎片框修正（11/26 凌晨；YOLO26 救援）。
YOLO26m-OBB EO 版排行榜輸（0.8914825，solar −0.00023），但目視它修好了最終檔的「碎片框」（test_537 / 221 / 388 / 594：
一片面板被切出細長小框）；輸的部分來自其他 688 張圖的邊界與「中間有白線的兩大塊被框成一片」（132 / 542，好壞未定）。
規則（不看答案、不指定影像）：EO 圖中，new 檔的一個框若吞掉 base 檔 ≥ 2 個框（每個 > 50% 面積在 new 框內），
且被吞的框裡至少有一個是「碎片」（面積 < 同圖 base 框面積中位數的 frac 倍（預設 0.5），且最長邊 < 同圖面板長邊中位數的 lfrac 倍（預設 0.75，排除影像邊緣被截的窄面板）、且不碰影像邊界），且被吞的都不是 crack
→ 把那些 base 框換成這個 new 框（標籤 solar_panel）；其他全部照 base。兩塊都很大的合併（可能是半片式面板中線）不採用。
11/26 加 kinds=（預設 EO；可用 IRgray_close,IRgray_dense,IRcol_dense 套到 IR 的 OBB 輸出）。
用法：python eo_fragfix.py new=submission_AUTO_OBBT_EOP_26.json base=FINAL_submission_AUTO_OBBT_EOP.json out=<輸出> [frac=0.5]
"""
import collections, hashlib, json, os, sys
import numpy as np
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def long_side(g):
    r = g.minimum_rotated_rectangle
    xy = list(r.exterior.coords)[:4]
    return max(Polygon([xy[0], xy[1], xy[1], xy[0]]).length / 2, Polygon([xy[1], xy[2], xy[2], xy[1]]).length / 2)


def main(new, base, out, frac=0.5, lfrac=0.75, kinds="EO"):
    kinds = set(kinds.split(","))
    N = json.load(open(os.path.join(ROOT, new), encoding="utf-8"))
    B = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    K = json.load(open(os.path.join(HERE, "test_kinds.json")))
    S = json.loads(json.dumps(B)); st = collections.Counter(); imgs = []
    for k in sorted(B):
        if K[k] not in kinds or N[k] == B[k]:
            continue
        GB = [poly(o["points"]) for o in B[k]]
        med = float(np.median([g.area for g, o in zip(GB, B[k]) if o["label"] == "solar_panel"] or [1]))
        medL = float(np.median([long_side(g) for g, o in zip(GB, B[k]) if o["label"] == "solar_panel"] or [1]))
        from PIL import Image
        W, Hh = Image.open(os.path.join(ROOT, "9_30_test_set", *k.split("/"))).size
        edge = lambda g: (lambda b: b[0] <= 3 or b[1] <= 3 or b[2] >= W - 4 or b[3] >= Hh - 4)(g.bounds)
        drop, add, used = set(), [], set()
        for o in N[k]:
            if o["label"] != "solar_panel":
                continue
            g = poly(o["points"])
            m = [j for j, h in enumerate(GB) if j not in used and g.intersects(h) and g.intersection(h).area > 0.5 * h.area]
            if len(m) < 2 or any(B[k][j]["label"] != "solar_panel" for j in m):
                continue
            if min(GB[j].area for j in m) >= frac * med:
                st["兩塊都大（不採用）"] += 1
                continue
            # 11/26 目視：影像邊緣被截的窄面板（長邊和正常面板一樣長、只是窄）不是碎片 → 碎片的最長邊要 < lfrac × 同圖面板長邊中位數
            # 同日：碎片也不能碰影像邊界（test_132 上排是被影像上緣截掉的兩片面板，下排同一條接縫仍是兩片）
            if not any(GB[j].area < frac * med and long_side(GB[j]) < lfrac * medL and not edge(GB[j]) for j in m):
                st["窄面板（長邊完整，不採用）"] += 1
                continue
            used.update(m); drop.update(m); add.append({"label": "solar_panel", "points": o["points"]})
            st["碎片合併（採用）"] += 1; st["被換掉的 base 框"] += len(m)
        if add:
            S[k] = [o for j, o in enumerate(B[k]) if j not in drop] + add
            imgs.append(k.split("/")[-1])
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), "影像", len(imgs), imgs[:20])
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["new"], o.get("base", "FINAL_submission_AUTO_OBBT_EOP.json"), o["out"], float(o.get("frac", 0.5)), float(o.get("lfrac", 0.75)), o.get("kinds", "EO"))
