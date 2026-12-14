# -*- coding: utf-8 -*-
"""方法 H：兩片面板被框成「上下疊的兩條長條」→ 合併後切成左右兩片（11/20）。
G（碰邊雙片框）拆開最上排後，第二排還有這種錯：test_321 / 351 / 373 的第二排兩欄，各被框成上下兩條（寬 ≈ 2 片、高 ≈ 半片）；
test_379 #58 是單純的雙片框（寬 2 片、高 1 片）。全部由 G 的同一個掃描找到、逐張目視確認。
做法：指定的框聯集 → 最小外接矩形 → 沿「比較水平的那一邊」切成兩片；切點用 G 的格子證據（相鄰那一排一片高的區域
被兩個不同的框分成兩段，前一段的比例）；兩片各用三尺寸四角模型修正 1 次；
採用條件：矩形度 ≥ .85、各 0.3～0.7 倍聯集、彼此重疊 ≤ 10%、和其他框重疊 ≤ 15%；裁到影像內。
用法：python strip_regroup.py base=FINAL_submission_FG.json out=submission_FGH.json
"""
import hashlib, json, os, sys
import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
sys.path.insert(0, HERE)
import quad_refine as Q
from grid_smooth import order

TAGS = ("_sp", "_s192sp", "_s256sp")
# 索引是 FINAL_submission_G_only.json / FINAL_submission_FG.json 裡的物件順序（F 沒動這幾張）。第 3 欄 = 固定切點（None = 用格子證據）。
# test_379：上排那裡有一個窄框，格子證據的切點偏到 0.65（右片變窄）；原圖接縫在正中間 → 固定 0.5。
# test_351 [140, 141]：新框和旁邊的斜框重疊 0.54，自動條件不採用 → 不列。
GROUPS = [("test/EO/image/test_321.jpg", [148, 149], None), ("test/EO/image/test_373.jpg", [90, 91], None),
          ("test/EO/image/test_379.jpg", [58], 0.5)]


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def rectness(g):
    return g.area / max(g.minimum_rotated_rectangle.area, 1e-9)


def main(base, out):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    nets = {m: [Q.load_net(m, t) for t in TAGS] for m in ("EO", "IR")}
    changes = []
    for k, drop, fixed in GROUPS:
        objs = S[k]; mod = "EO" if "/EO/" in k else "IR"
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        B = box(0, 0, W, H)
        P = [poly(o["points"]) for o in objs]
        keep_idx = [i for i in range(len(objs)) if i not in drop]
        tree = STRtree([P[i] for i in keep_idx])
        U = unary_union([P[i] for i in drop])
        TL, TR, BR, BL = order(np.array(U.minimum_rotated_rectangle.exterior.coords)[:4])
        # 沿比較水平的那一邊切
        if abs((TR - TL)[0]) >= abs((BL - TL)[0]):
            a0, a1, b0, b1 = TL, TR, BL, BR
        else:
            a0, a1, b0, b1 = TL, BL, TR, BR
        plen = np.linalg.norm(b0 - a0)
        perp = (b0 - a0) / max(plen, 1e-6)
        t_cut = None
        for side in (0, 1):
            e0, e1 = (b0, b1) if side == 0 else (a0, a1)
            dd = perp if side == 0 else -perp
            Z = Polygon([e0 + dd * 0.1 * plen, e1 + dd * 0.1 * plen, e1 + dd * 0.9 * plen, e0 + dd * 0.9 * plen]).intersection(B)
            if Z.area <= 0:
                continue
            parts = sorted([(P[keep_idx[int(x)]].intersection(Z).area / Z.area, keep_idx[int(x)]) for x in tree.query(Z)], reverse=True)
            if len(parts) >= 2 and parts[0][0] >= 0.25 and parts[1][0] >= 0.25 and parts[0][0] + parts[1][0] >= 0.8:
                ax = e1 - e0; L2 = float(np.dot(ax, ax))
                segs = sorted((float(np.dot(np.array(P[j].intersection(Z).centroid.coords[0]) - e0, ax) / L2), cov) for cov, j in parts[:2])
                t_cut = segs[0][1] / (segs[0][1] + segs[1][1])
                break
        if fixed is not None:
            t_cut = fixed
        if t_cut is None or not 0.3 <= t_cut <= 0.7:
            print(k.split("/")[-1], "沒有格子證據 → 不改"); continue
        m0 = a0 + (a1 - a0) * t_cut; m1 = b0 + (b1 - b0) * t_cut
        halves = [order(np.array([a0, m0, m1, b0])), order(np.array([m0, a1, b1, m1]))]
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        g = []
        for h in halves:
            rs = [Q.refine(n, img, [h.tolist()], iters=1)[0] for n in nets[mod]]
            g.append(poly(order(sum(rs) / len(rs)).tolist()).intersection(B))
        ov = max([x.intersection(P[i]).area / x.area for x in g for i in keep_idx if x.intersects(P[i])] or [0.0])
        ok = all(rectness(x) >= 0.85 and 0.3 * U.area <= x.area <= 0.7 * U.area for x in g) and \
            g[0].intersection(g[1]).area <= 0.1 * min(g[0].area, g[1].area) and ov <= 0.15
        print("%s 刪 %s → 2 片（切點 %.2f、矩形度 %s、和其他框重疊 %.3f）→ %s" % (
            k.split("/")[-1], drop, t_cut, [round(rectness(x), 3) for x in g], ov, "採用" if ok else "不採用"))
        if not ok:
            continue
        new = [[[round(float(x), 2), round(float(y), 2)] for x, y in list(gg.exterior.coords)[:-1]] for gg in g]
        S[k] = [objs[i] for i in keep_idx] + [{"label": "solar_panel", "points": q} for q in new]
        changes.append(dict(key=k, dropped=[objs[i]["points"] for i in drop], new=new, t_cut=round(t_cut, 3)))
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "strip_regroup_changes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_FG.json"), o["out"])
