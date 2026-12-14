# -*- coding: utf-8 -*-
"""方法 J：把「太窄、旁邊留一條沒框到的縫」的框加寬（11/20）。
I 的窄條掃描裡有 4 條是兩個框之間的縫（EO test_093 / 383 / 423 / 586 上緣；383 那條是 G 拆分時右半片被修正往右推出的 28 px）。
做法：縫兩側的框中，比鄰近正常面板（最近 6 片、不碰邊）窄的那個 → 換成「它 ∪ 縫」的最小外接矩形（不做模型修正）；
採用條件：加寬後寬度 ≤ 1.15 倍正常面板、矩形度 ≥ .9、和其他框重疊 ≤ 10%。
用法：python gap_close.py base=submission_FGHI.json out=submission_FGHIJ.json
"""
import hashlib, json, os, sys
import numpy as np
from shapely.geometry import Polygon, box

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from grid_smooth import order

GAPS = [("test/EO/image/test_093.jpg", [1768, 0, 32, 117]), ("test/EO/image/test_383.jpg", [1847, 0, 25, 111]),
        ("test/EO/image/test_423.jpg", [1788, 0, 25, 75]), ("test/EO/image/test_586.jpg", [1773, 0, 19, 82])]


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def width_along(g, ux):
    """多邊形沿水平方向（ux）的寬度。"""
    c = np.array(g.exterior.coords)
    return float((c @ ux).max() - (c @ ux).min())


def main(base, out):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    changes = []
    ux = np.array([1.0, 0.0])
    for k, (x, y, w, h) in GAPS:
        W, H = 1920, 1080
        objs = S[k]; P = [poly(o["points"]) for o in objs]
        G = box(x - 2, y - 2, x + w + 2, y + h + 2)
        side = [i for i, p in enumerate(P) if objs[i]["label"] == "solar_panel" and p.intersects(G.buffer(3)) and
                p.centroid.y < y + h + 20]
        normal = [p for p in P if min(min(a, b, W - a, H - b) for a, b in p.exterior.coords) > 2 and len(p.exterior.coords) == 5]
        c = np.array([x + w / 2, y + h / 2])
        normal.sort(key=lambda p: np.linalg.norm(np.array(p.centroid.coords[0]) - c))
        nu = float(np.median([width_along(p, ux) for p in normal[:6]]))
        best = None
        for i in side:
            wi = width_along(P[i], ux)
            U = P[i].union(G).minimum_rotated_rectangle.intersection(box(0, 0, W, H))
            wu = width_along(U, ux)
            ov = max([U.intersection(P[j]).area / U.area for j in range(len(P)) if j != i and U.intersects(P[j])] or [0.0])
            if wi < 0.95 * nu and wu <= 1.15 * nu and ov <= 0.10 and U.area / U.minimum_rotated_rectangle.area >= 0.9:
                if best is None or wi < best[1]:
                    best = (i, wi, wu, ov, U)
        if best is None:
            print(k.split("/")[-1], [x, y, w, h], "沒有可加寬的框（正常寬 %.0f）" % nu); continue
        i, wi, wu, ov, U = best
        pts = [[round(float(a), 2), round(float(b), 2)] for a, b in list(order(np.array(U.exterior.coords)[:4]))]
        print("%s 框 %d 寬 %.0f → %.0f（正常 %.0f）、和其他框重疊 %.3f" % (k.split("/")[-1], i, wi, wu, nu, ov))
        changes.append(dict(key=k, j=i, old=objs[i]["points"], new=pts))
        objs[i] = dict(objs[i], points=pts)
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "gap_close_changes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "submission_FGHI.json"), o["out"])
