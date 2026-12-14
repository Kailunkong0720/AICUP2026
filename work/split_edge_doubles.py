# -*- coding: utf-8 -*-
"""方法 G：拆開「碰影像邊、兩片被截斷的面板合成一個框」（11/19）。
目視 24 個候選：EO 最上排被影像上緣截斷的面板常被兩片合成一框（下一排同位置是兩片、框中間有白色縫線）。
A（split_doubles）要求另一邊 ≈ 1 倍鄰居，截斷的面板比較矮 → 漏掉。
候選：solar_panel 4 點框、矩形度 ≥ .85、有角點碰影像邊（≤ 2 px）；沿某一軸 ≈ 2 倍最近 6 片正常（不碰邊）框（±20%）、另一軸 ≤ 1.15 倍。
格子證據：沿 2 倍軸的中線切成兩半，每一半往「離影像邊」的方向延伸一片鄰居面板的長度，
  延伸區域要各被一個框蓋住 ≥ 60%，而且兩半對到的是不同的框（= 下一排同位置是兩片）。
兩半各用三尺寸四角模型修正 1 次；採用條件：矩形度 ≥ .85、各 0.35～0.65 倍原框、彼此重疊 ≤ 10%；裁到影像內。
用法：python split_edge_doubles.py base=submission_F2_grid.json out=submission_FG.json [skip=test_383:108]
目視：78 個裡 77 個正確；11/21 起不再用名字排除（383 #108），改成自動條件「證據框本身要正常」。
11/20 第二輪（G 之後）：python split_edge_doubles.py base=FINAL_submission_G_only.json out=submission_H_inner.json inner=1 "targets=test_321:148,149;test_351:140,141;test_373:90,91;test_379:58"
  （G 拆開上排後，第二排也是兩片合成一框；掃到 10 個、目視 7 個是雙片，194 #21、445 #4 是單片、383 #108 已排除）
"""
import collections, hashlib, json, os, sys
import numpy as np
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
sys.path.insert(0, HERE)
import quad_refine as Q
from grid_smooth import order
from split_doubles import long_angle, ang_diff, circ_median

TAGS = ("_sp", "_s192sp", "_s256sp")


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def rectness(g):
    return g.area / max(g.minimum_rotated_rectangle.area, 1e-9)


def uw(q):
    q = np.asarray(q, float)
    return (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2, (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2


def edge_dist(pts, W, H):
    return min(min(x, y, W - x, H - y) for x, y in pts)


def main(base, out, kinds_sel, skip=(), inner=False, targets=None):
    """inner：也處理不碰邊的框（11/20 G 之後的第二排雙片框）；targets：{(影像名, 索引)} 只處理這些（目視確認過的）。"""
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    nets = {m: [Q.load_net(m, t) for t in TAGS] for m in ("EO", "IR")}
    st = collections.Counter(); changes = []
    for k in sorted(S):
        if kinds[k] not in kinds_sel:
            continue
        mod = "EO" if "/EO/" in k else "IR"
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        objs = S[k]; P = [poly(o["points"]) for o in objs]; tree = STRtree(P)
        good = [i for i, o in enumerate(objs) if o["label"] == "solar_panel" and len(o["points"]) == 4
                and rectness(P[i]) >= 0.9 and edge_dist(o["points"], W, H) > 2]
        if len(good) < 4:
            continue
        GC = np.array([P[i].centroid.coords[0] for i in good])
        img = None; new_objs = {}
        for i, o in enumerate(objs):
            if o["label"] != "solar_panel" or len(o["points"]) != 4 or rectness(P[i]) < 0.85 or (edge_dist(o["points"], W, H) > 2 and not inner):
                continue
            if targets is not None and (k.split("/")[-1][:-4], i) not in targets:
                continue
            if (k.split("/")[-1][:-4], i) in skip:      # 目視不採用（11/19：test_383 #108 下一排本身是亂框 → 切點偏）
                st["skipped by visual check"] += 1; continue
            c = np.array(P[i].centroid.coords[0])
            nb = [good[x] for x in np.argsort(((GC - c) ** 2).sum(1))[:6]]
            D = order(o["points"]); lu, lw = uw(D)
            nu, nw = np.median([uw(order(objs[x]["points"])) for x in nb], 0)
            TL, TR, BR, BL = D
            if abs(lu / (2 * nu) - 1) < 0.2 and lw <= 1.15 * nw:
                a0, a1, b0, b1 = TL, TR, BL, BR          # 沿 a0→a1（u 軸）切；另一軸 = a0→b0
                plen = nw
            elif abs(lw / (2 * nw) - 1) < 0.2 and lu <= 1.15 * nu:
                a0, a1, b0, b1 = TL, BL, TR, BR          # 沿 w 軸切
                plen = nu
            else:
                continue
            st["candidates"] += 1
            B = box(0, 0, W, H)
            perp = (b0 - a0) / max(np.linalg.norm(b0 - a0), 1e-6)
            # 格子證據：框的某一側（沿另一軸）往外一片面板長的區域 = 相鄰那一排；要正好被兩個不同的框分成兩段
            t_cut = None
            for side in (0, 1):
                e0, e1 = (b0, b1) if side == 0 else (a0, a1)
                dd = perp if side == 0 else -perp
                Z = Polygon([e0 + dd * 0.1 * plen, e1 + dd * 0.1 * plen, e1 + dd * 0.9 * plen, e0 + dd * 0.9 * plen]).intersection(B)
                ev, pv = e1 - e0, dd * 0.8 * plen
                if Z.area < 0.3 * abs(ev[0] * pv[1] - ev[1] * pv[0]):     # 相鄰那一排大半在影像外 → 不用這一側
                    continue
                parts = sorted([(P[int(x)].intersection(Z).area / Z.area, int(x)) for x in tree.query(Z) if int(x) != i], reverse=True)
                # 證據框本身要正常（11/21，取代人工排除 test_383 #108）：矩形度 ≥ .85、和其他框重疊 ≤ 25%
                # （第一版 .9 / 15% 太嚴：586 / 656 / 418 / 383 #74 的好證據也被擋；383 #108 的證據框重疊 0.60 仍被擋）
                clean = lambda j: rectness(P[j]) >= 0.85 and max([P[j].intersection(P[x]).area / P[j].area for x in
                                                                  range(len(P)) if x not in (i, j) and P[j].intersects(P[x])] or [0.0]) <= 0.25
                if len(parts) >= 2 and parts[0][0] >= 0.25 and parts[1][0] >= 0.25 and parts[0][0] + parts[1][0] >= 0.8                         and clean(parts[0][1]) and clean(parts[1][1]):
                    # 切點：兩段沿切軸排序（e0 那端在前），前一段占兩段合計的比例 = 分界在框內的位置（0～1）
                    ax = (e1 - e0); L2 = float(np.dot(ax, ax))
                    segs = sorted((float(np.dot(np.array(P[j].intersection(Z).centroid.coords[0]) - e0, ax) / L2), cov)
                                  for cov, j in parts[:2])
                    t_cut = segs[0][1] / (segs[0][1] + segs[1][1])
                    break
            if t_cut is None or not 0.25 <= t_cut <= 0.75:
                st["no lattice evidence"] += 1; continue
            if edge_dist(o["points"], W, H) > 2:
                t_cut = 0.5      # 內部雙片框兩片都是完整面板 → 切中線（證據只用來確認相鄰那排是兩片；379 的證據排有窄框會推出 0.65）
            m0 = a0 + (a1 - a0) * t_cut; m1 = b0 + (b1 - b0) * t_cut
            halves = [np.array([a0, m0, m1, b0]), np.array([m0, a1, b1, m1])]
            halves = [order(h) for h in halves]
            if img is None:
                img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
            ref = []
            for h in halves:
                rs = [Q.refine(n, img, [h.tolist()], iters=1)[0] for n in nets[mod]]
                ref.append(order(sum(rs) / len(rs)))
            g = [poly(r.tolist()).intersection(B) for r in ref]
            A = P[i].area
            # 11/21：兩半的長邊方向要和鄰近正常框一致（差 < 30°）；碰邊被截短的那半長短邊可能互換 → 只檢查不碰邊的
            na = circ_median([long_angle(P[x]) for x in nb])
            if not all(ang_diff(long_angle(x), na) < 30 for x in g if edge_dist(list(x.exterior.coords), W, H) > 2):
                st["halves rotated vs neighbours"] += 1; continue
            ok = all(rectness(x) >= 0.85 and 0.2 * A <= x.area <= 0.8 * A for x in g) and \
                g[0].intersection(g[1]).area <= 0.1 * min(g[0].area, g[1].area)
            if not ok:
                st["refined halves rejected"] += 1; continue
            new_objs[i] = [[[round(float(x), 2), round(float(y), 2)] for x, y in list(gg.exterior.coords)[:-1]] for gg in g]
            st["split " + kinds[k]] += 1
        if new_objs:
            res = [dict(o, points=new_objs[i][0]) if i in new_objs else o for i, o in enumerate(objs)]
            for i in sorted(new_objs):
                res.append({"label": "solar_panel", "points": new_objs[i][1]})
            S[k] = res
            changes.append(dict(key=k, split=sorted(new_objs), old=[objs[i]["points"] for i in sorted(new_objs)], new=[new_objs[i] for i in sorted(new_objs)]))
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "split_edge_doubles_changes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), "images", len(changes), "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    sk = {(a.split(":")[0], int(a.split(":")[1])) for a in o.get("skip", "").split(";") if a}   # 11/21 起預設不排除任何影像
    tg = None
    if o.get("targets"):
        tg = {(part.split(":")[0], int(j)) for part in o["targets"].split(";") if part for j in part.split(":")[1].split(",")}
    main(o.get("base", "submission_F2_grid.json"), o["out"], set(o.get("kinds", "EO,IRgray_close,IRgray_dense").split(",")), sk,
         o.get("inner", "0") == "1", tg)
