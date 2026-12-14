# -*- coding: utf-8 -*-
"""方法 H：兩片面板被框成「上下疊的兩條長條」→ 合併後切成左右兩片（11/20）。
G（碰邊雙片框）拆開最上排後，第二排還有這種錯：test_321 / 351 / 373 的第二排兩欄，各被框成上下兩條（寬 ≈ 2 片、高 ≈ 半片）；
test_379 #58 是單純的雙片框（寬 2 片、高 1 片）。全部由 G 的同一個掃描找到、逐張目視確認。
做法：指定的框聯集 → 最小外接矩形 → 沿「比較水平的那一邊」切成兩片；切點用 G 的格子證據（相鄰那一排一片高的區域
被兩個不同的框分成兩段，前一段的比例）；兩片各用三尺寸四角模型修正 1 次；
採用條件：矩形度 ≥ .85、各 0.3～0.7 倍聯集、彼此重疊 ≤ 10%、和其他框重疊 ≤ 15%；裁到影像內。
11/21 起自動找「上下兩條長條」（find_groups），不再手動列影像；相鄰排證據不乾淨時切在中線。
用法：python strip_regroup.py base=<輸入> out=<輸出>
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
from split_doubles import long_angle, ang_diff, circ_median

TAGS = ("_sp", "_s192sp", "_s256sp")
GROUPS = []   # 11/21 起不再手動列影像（舊版見 _strip_regroup_manual_1120.py），改由 find_groups() 自動找


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def rectness(g):
    return g.area / max(g.minimum_rotated_rectangle.area, 1e-9)


def sides(g):
    c = np.array(g.minimum_rotated_rectangle.exterior.coords)[:4]
    a, b = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])
    return min(a, b), max(a, b)


def find_groups(objs, P, W, H):
    """上下相鄰的兩條長條：各自長邊 ≈ 2 倍面板短邊（±20%）、短邊 ≈ 0.5 倍面板長邊（±25%），
    聯集最小外接矩形填滿 ≥ 90%、長邊 ≈ 2 倍面板短邊、短邊 ≈ 面板長邊（±20%）。面板尺寸 = 最近 6 片正常框（不含這兩條）。"""
    # 參考鄰居只用不碰影像邊的正常框（碰邊截斷的框比較矮、方向也可能是橫的 → 面板尺寸 / 方向會被拉偏）
    good = [i for i, o in enumerate(objs) if o["label"] != "crack" and len(o["points"]) == 4 and rectness(P[i]) >= 0.9
            and min(min(x, y, W - x, H - y) for x, y in o["points"]) > 2]
    cand = [i for i, o in enumerate(objs) if o["label"] == "solar_panel" and len(o["points"]) == 4 and rectness(P[i]) >= 0.85]
    out, used = [], set()
    for a in cand:
        for b in cand:
            if b <= a or a in used or b in used or not P[a].buffer(3).intersects(P[b]):
                continue
            U = P[a].union(P[b]); R = U.minimum_rotated_rectangle
            if U.area < 0.9 * R.area:
                continue
            nb = sorted((x for x in good if x not in (a, b)), key=lambda x: P[x].centroid.distance(U.centroid))[:6]
            if len(nb) < 3:
                continue
            ps, pl = np.median([sides(P[x]) for x in nb], 0)
            ok = all(abs(sides(P[x])[1] / (2 * ps) - 1) <= 0.2 and abs(sides(P[x])[0] / (0.5 * pl) - 1) <= 0.25 for x in (a, b))
            # 長條的長邊和鄰近面板的長邊垂直（差 > 60°）；兩片正常面板並排時方向和鄰居相同 → 只看尺寸會誤判（面板長寬比約 1.7）
            na = circ_median([long_angle(P[x]) for x in nb])
            ok = ok and all(ang_diff(long_angle(P[x]), na) > 60 for x in (a, b))
            us, ul = sides(R)
            ok = ok and abs(ul / (2 * ps) - 1) <= 0.2 and abs(us / pl - 1) <= 0.2
            if ok:
                out.append([a, b]); used |= {a, b}
    return out


def main(base, out):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    nets = {m: [Q.load_net(m, t) for t in TAGS] for m in ("EO", "IR")}
    changes = []
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    todo = []
    for k in sorted(S):
        if kinds[k].startswith("IRcol"):
            continue
        Wk, Hk = (1920, 1080) if "/EO/" in k else (640, 512)
        Pk = [poly(o["points"]) for o in S[k]]
        for grp in find_groups(S[k], Pk, Wk, Hk):
            todo.append((k, grp, None))
    done_keys = set()
    for k, drop, fixed in todo:
        if k in done_keys:            # 同一張圖的第二組：索引已變，留給下一輪（實際上每張最多一組）
            continue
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
            clean = lambda j: rectness(P[j]) >= 0.9 and max([P[j].intersection(P[x]).area / P[j].area for x in keep_idx
                                                             if x != j and P[j].intersects(P[x])] or [0.0]) <= 0.15
            if len(parts) >= 2 and parts[0][0] >= 0.25 and parts[1][0] >= 0.25 and parts[0][0] + parts[1][0] >= 0.8                     and clean(parts[0][1]) and clean(parts[1][1]):
                ax = e1 - e0; L2 = float(np.dot(ax, ax))
                segs = sorted((float(np.dot(np.array(P[j].intersection(Z).centroid.coords[0]) - e0, ax) / L2), cov) for cov, j in parts[:2])
                t_cut = segs[0][1] / (segs[0][1] + segs[1][1])
                break
        if t_cut is None or not 0.3 <= t_cut <= 0.7:
            t_cut = 0.5                 # 相鄰排沒有乾淨的證據 → 中線（聯集本身已確認是 2 × 1 片）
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
        done_keys.add(k)
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "strip_regroup_changes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_FG.json"), o["out"])
