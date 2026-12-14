# -*- coding: utf-8 -*-
"""方法 C：被切成兩半的面板合回一片（11/17 晚；和 split_doubles 相反；10/? eo_frag 只處理 EO 上下中線，Public solar +0.00031）。
候選 = lattice_audit.json 的 half 配對（兩框各 0.35～0.65 倍鄰居、聯集外接矩形 ≈ 一片）。
格子證據：聯集矩形沿自己的高 / 寬平移一格，平移區域裡要有「一個」框占 ≥ 70%（隔壁同位置是完整的一片），
且平移區域內沒有第二個占 > 25% 的框 → 合併；合併框 = 聯集最小外接矩形經三尺寸四角模型修正 1 次，
採用條件：矩形度 ≥ .9、面積 0.8～1.25 倍鄰近完整框、和其他框重疊 ≤ 15%。只動 solar_panel。
用法：python merge_halves.py base=FINAL_submission_cf2_grid2.json out=submission_C_merge.json
"""
import collections, hashlib, json, os, sys
import numpy as np
import cv2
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


def main(base, out):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    pairs = collections.defaultdict(list)
    for c in json.load(open(os.path.join(HERE, "lattice_audit.json"), encoding="utf-8")):
        if c["type"] == "half" and not c["kind"].startswith("IRcol"):
            pairs[c["key"]].append((c["j"], c["j2"]))
    nets = {m: [Q.load_net(m, t) for t in TAGS] for m in ("EO", "IR")}
    st = collections.Counter(); changes = []
    for k, prs in sorted(pairs.items()):
        mod = "EO" if "/EO/" in k else "IR"
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        objs = S[k]; P = [poly(o["points"]) for o in objs]; tree = STRtree(P)
        used = set(); merged = {}; img = None
        for a, b in prs:
            if a in used or b in used or objs[a]["label"] != "solar_panel" or objs[b]["label"] != "solar_panel":
                continue
            # 被影像邊截斷的面板本來就只露出一部分（不是被切成兩半）→ 碰邊的不合併（第一版 61 個裡大多錯在這裡）
            if any(min(x, y, W - x, H - y) <= 1.5 for i in (a, b) for x, y in objs[i]["points"]):
                st["touches image edge"] += 1; continue
            U = P[a].union(P[b]).minimum_rotated_rectangle
            D = order(np.array(U.exterior.coords)[:4])
            TL, TR, BR, BL = D
            ok_ev = False
            for shift in (BL - TL, TL - BL, TR - TL, TL - TR):
                Z = Polygon(D + shift).intersection(box(0, 0, W, H))
                if Z.area < 0.5 * U.area:
                    continue
                parts = sorted([P[int(x)].intersection(Z).area / Z.area for x in tree.query(Z) if int(x) not in (a, b)], reverse=True)
                if parts and parts[0] >= 0.7 and (len(parts) < 2 or parts[1] <= 0.25):
                    ok_ev = True; break
            if not ok_ev:
                st["no lattice evidence"] += 1; continue
            if img is None:
                img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
            rs = [Q.refine(n, img, [D.tolist()], iters=1)[0] for n in nets[mod]]
            q = order(sum(rs) / len(rs)); g = poly(q.tolist())
            near = [P[int(x)].area for x in tree.query(g.buffer(g.length)) if int(x) not in (a, b) and rectness(P[int(x)]) >= 0.9]
            med = float(np.median(near)) if near else U.area
            others = [P[i] for i in range(len(P)) if i not in (a, b)]
            ov = max([g.intersection(o).area / g.area for o in others if g.intersects(o)] or [0.0])
            if rectness(g) >= 0.9 and 0.8 * med <= g.area <= 1.25 * med and ov <= 0.15:
                g = g.intersection(box(0, 0, W, H))
                merged[a] = [[round(float(x), 2), round(float(y), 2)] for x, y in list(g.exterior.coords)[:-1]]
                used |= {a, b}; merged.setdefault("drop", []).append(b); merged.setdefault("pairs", []).append((a, b)); st["merged"] += 1
            else:
                st["merged box rejected"] += 1
        if any(isinstance(x, int) for x in merged):
            drop = set(merged.get("drop", []))
            res = [dict(o, points=merged[i]) if i in merged else o for i, o in enumerate(objs) if i not in drop]
            done = merged["pairs"]
            changes.append(dict(key=k, pairs=done, new=[merged[a] for a, b in done],
                                halves=[[objs[a]["points"], objs[b]["points"]] for a, b in done]))
            S[k] = res
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "merge_halves_changes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), "images", len(changes), "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_cf2_grid2.json"), o["out"])
