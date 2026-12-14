# -*- coding: utf-8 -*-
"""方法 D：補格子裡漏掉的面板（11/18；A/B/C 的框結構修正在 Public 都有效）。
候選 = lattice_audit.json 的 hole：正常框 ± 行 / 列向量得到的格子，重心不在任何框內、和所有框重疊 < 15%、
框內 ≥ 85% 前景（測試圖模組外塗黑）。這裡再收緊：和現有框重疊 ≤ 5%（test_590 那格 12% 跨兩片，目視不對）。
做法：格子用三尺寸四角模型修正 1 次；採用條件：矩形度 ≥ .9、面積 0.75～1.3 倍格子、和現有框重疊 ≤ 15%；裁到影像內。
新增 solar_panel（無 reason）。目視 7 / 8 是真的漏框（EO 294 / 393 / 626、彩色 227、近拍 274 / 438、密集 358）。
用法：python fill_holes.py base=submission_ABC_seam.json out=submission_ABCD_holes.json
"""
import collections, hashlib, json, os, sys
import numpy as np
from shapely.geometry import Polygon, box

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
sys.path.insert(0, HERE)
import quad_refine as Q
from grid_smooth import order

TAGS = ("_sp", "_s192sp", "_s256sp")


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def rectness(g):
    return g.area / max(g.minimum_rotated_rectangle.area, 1e-9)


def main(base, out, max_ov=0.05):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    holes = [c for c in json.load(open(os.path.join(HERE, "lattice_audit.json"), encoding="utf-8")) if c["type"] == "hole"]
    nets = {m: [Q.load_net(m, t) for t in TAGS] for m in ("EO", "IR")}
    st = collections.Counter(); changes = []
    for c in holes:
        k = c["key"]; mod = "EO" if "/EO/" in k else "IR"
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        cell = np.array(c["cell"], float); g0 = Polygon(cell)
        P = [poly(o["points"]) for o in S[k]]
        ov0 = max([g0.intersection(p).area / g0.area for p in P if g0.intersects(p)] or [0.0])
        if ov0 > max_ov:
            st["overlaps existing > %.2f" % max_ov] += 1; continue
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        rs = [Q.refine(n, img, [order(cell).tolist()], iters=1)[0] for n in nets[mod]]
        g = poly(order(sum(rs) / len(rs)).tolist())
        ov = max([g.intersection(p).area / g.area for p in P if g.intersects(p)] or [0.0])
        if not (rectness(g) >= 0.9 and 0.75 * g0.area <= g.area <= 1.3 * g0.area and ov <= 0.15):
            st["refined box rejected"] += 1; continue
        g = g.intersection(box(0, 0, W, H))
        pts = [[round(float(x), 2), round(float(y), 2)] for x, y in list(g.exterior.coords)[:-1]]
        S[k] = S[k] + [{"label": "solar_panel", "points": pts}]
        changes.append(dict(key=k, kind=c["kind"], cell=c["cell"], new=pts, ov=round(ov, 3)))
        st["added " + c["kind"]] += 1
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "fill_holes_changes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "submission_ABC_seam.json"), o["out"], float(o.get("max_ov", 0.05)))
