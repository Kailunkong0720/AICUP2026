# -*- coding: utf-8 -*-
"""方法 A：雙片框拆成兩片（11/17 晚；grid2 在 Public +0.000032，其中主要是 EO 雙片框拆開）。
候選 = lattice_audit.json 的 double（面積 1.7～2.4 倍鄰居、一邊約 2 倍）。只靠大小會誤判（抽樣 20 個只有 5 個真的），
所以加「格子證據」：把框沿自己的高 / 寬方向平移一格，平移後的區域裡要有 ≥ 2 個框各占 25～75%、合計 ≥ 70%
（= 隔壁那排同樣寬度內是兩片）→ 沿垂直方向的中線拆成兩半；兩半各用三尺寸四角模型修正 1 次，
採用條件：兩半都矩形度 ≥ .9、面積各 0.35～0.65 倍原框、彼此重疊 ≤ 10%。類別 / 理由不變（只拆 solar_panel）。
用法：python split_doubles.py base=FINAL_submission_cf2_grid2.json out=submission_TC_grid2_split.json
"""
import collections, hashlib, json, os, sys
import numpy as np
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
import quad_refine as Q
from grid_smooth import order

TAGS = ("_sp", "_s192sp", "_s256sp")


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def rectness(g):
    return g.area / max(g.minimum_rotated_rectangle.area, 1e-9)


def long_angle(g):
    """最小外接矩形長邊的方向（0～180 度）。"""
    c = np.array(g.minimum_rotated_rectangle.exterior.coords)[:4]
    e = c[1] - c[0] if np.linalg.norm(c[1] - c[0]) >= np.linalg.norm(c[2] - c[1]) else c[2] - c[1]
    return float(np.degrees(np.arctan2(e[1], e[0])) % 180)


def ang_diff(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def circ_median(angs):
    """0～180 度角的中位方向（倍角後取平均方向）。"""
    z = np.mean(np.exp(2j * np.radians(angs)))
    return float(np.degrees(np.angle(z)) / 2 % 180)


def evidence(D, P, tree, skip, W, H):
    """回傳要拆的方向：'u'（沿寬拆成左右兩片）、'w'（沿高拆成上下兩片）或 None。"""
    TL, TR, BR, BL = D
    u, w = TR - TL, BL - TL
    for shift, split in ((w, "u"), (-w, "u"), (u, "w"), (-u, "w")):
        Z = Polygon(D + shift).intersection(box(0, 0, W, H))
        if Z.area < 0.5 * Polygon(D).area:
            continue
        parts = []
        for x in tree.query(Z):
            x = int(x)
            if x == skip:
                continue
            a = P[x].intersection(Z).area
            if a > 0.2 * P[x].area:
                parts.append(a / Z.area)
        big = [p for p in parts if 0.25 <= p <= 0.75]
        if len(big) >= 2 and sum(big) >= 0.7:
            return split
    return None


def main(base, out):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cands = collections.defaultdict(set)
    for c in json.load(open(os.path.join(HERE, "lattice_audit.json"), encoding="utf-8")):
        if c["type"] == "double" and not c["kind"].startswith("IRcol"):
            cands[c["key"]].add(c["j"])
    nets = {m: [Q.load_net(m, t) for t in TAGS] for m in ("EO", "IR")}
    st = collections.Counter(); changes = []
    for k, js in sorted(cands.items()):
        mod = "EO" if "/EO/" in k else "IR"
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        objs = S[k]; P = [poly(o["points"]) for o in objs]; tree = STRtree(P)
        img = None; new_objs = {}
        for j in sorted(js):
            if objs[j]["label"] != "solar_panel" or len(objs[j]["points"]) != 4:
                st["skip non-4pt"] += 1; continue
            D = order(objs[j]["points"])
            d = evidence(D, P, tree, j, W, H)
            if d is None:
                st["no lattice evidence"] += 1; continue
            TL, TR, BR, BL = D
            if d == "u":
                mt, mb = (TL + TR) / 2, (BL + BR) / 2
                halves = [np.array([TL, mt, mb, BL]), np.array([mt, TR, BR, mb])]
            else:
                ml, mr = (TL + BL) / 2, (TR + BR) / 2
                halves = [np.array([TL, TR, mr, ml]), np.array([ml, mr, BR, BL])]
            if img is None:
                img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
            ref = []
            for h in halves:
                rs = [Q.refine(n, img, [h.tolist()], iters=1)[0] for n in nets[mod]]
                ref.append(order(sum(rs) / len(rs)))
            g = [poly(r.tolist()) for r in ref]
            A = P[j].area
            ok = all(rectness(x) >= 0.9 and 0.35 * A <= x.area <= 0.65 * A for x in g) and g[0].intersection(g[1]).area <= 0.1 * min(g[0].area, g[1].area)
            # 11/21（取代人工還原 test_593）：兩半的長邊方向要和最近 6 片正常框的長邊方向一致（差 < 30°）
            # → 拆錯方向時兩半會轉 90°（面板長寬比約 2，只看尺寸分不出來）
            nbr = sorted((x for x in range(len(P)) if x != j and len(objs[x]["points"]) == 4 and rectness(P[x]) >= 0.9),
                         key=lambda x: P[x].centroid.distance(P[j].centroid))[:6]
            if ok and nbr:
                na = circ_median([long_angle(P[x]) for x in nbr])
                ok = all(ang_diff(long_angle(x), na) < 30 for x in g)
                if not ok:
                    st["halves rotated vs neighbours"] += 1; continue
            if not ok:
                st["refined halves rejected"] += 1; continue
            B = box(0, 0, W, H)
            new_objs[j] = [[[round(float(x), 2), round(float(y), 2)] for x, y in list(gg.intersection(B).exterior.coords)[:-1]] for gg in g]
            st["split"] += 1
        if new_objs:
            res = []
            for i, o in enumerate(objs):
                if i in new_objs:
                    res.append(dict(o, points=new_objs[i][0]))
                else:
                    res.append(o)
            for i in sorted(new_objs):
                res.append({"label": "solar_panel", "points": new_objs[i][1]})
            S[k] = res
            changes.append(dict(key=k, split=sorted(new_objs), old=[objs[i]["points"] for i in sorted(new_objs)], new=[new_objs[i] for i in sorted(new_objs)]))
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "split_doubles_changes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), "images", len(changes), "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_cf2_grid2.json"), o["out"])
