# -*- coding: utf-8 -*-
"""自動版 E / I / J（11/21：使用者要求不得手動指定影像）——依「前景未覆蓋」與「碎片群」規則，對全部 EO / 灰階 IR 影像執行：
  1. 加寬（J）：沒框到的窄縫（短邊 ≤ 0.5 倍面板短邊、填滿 ≥ 70%、面積 ≥ 0.05 倍中位）旁邊，比正常面板窄（< 0.95 倍）的框
     → 換成「它 ∪ 縫」的最小外接矩形；加寬後 ≤ 1.15 倍面板短邊、矩形度 ≥ .9、和其他框重疊 ≤ 10%。
  2. 碎片群（E：test_117 型）：面積 < 0.25 倍第 75 百分位的框（碰邊也算），彼此相連（外擴 3 px）≥ 3 個成一群
     → 換成「整群 ∪ 相鄰沒框到的前景」的最小外接矩形，四角模型修正 1 次；新框蓋住 ≥ 70% 的其他框一起併入；
     面積 0.4～1.5 倍附近正常框（截斷面板可能較小）、矩形度 ≥ .85、和其他框重疊 ≤ 15%。
  3. 補框（D / E / I）：沒框到的前景區塊（計算覆蓋時不算面積 < 0.25 倍第 75 百分位的小框）、填滿 ≥ 70%，且
     內部：面積 ≥ 0.5 倍中位、短邊 ≥ 0.5 倍面板短邊；碰影像邊：面積 ≥ 0.1 倍中位、沿影像邊那一邊 = 面板長邊或短邊 ±15%（被截斷的面板）
     → 起始 = 區塊最小外接矩形外擴 2 px，四角模型修正 1 次（和起始 IoU < 0.7 就用起始）→ 裁到影像內；重疊 ≤ 15% 才加。
  4. 碎片：solar_panel 面積 < 0.3 倍第 75 百分位、≥ 85% 在另一個 solar_panel 框內 → 刪（重複指派 s = 0）。
面板尺寸 = 該處最近 6 片正常框（4 點、矩形度 ≥ .9、不碰邊）的短邊 / 長邊中位。彩色 IR 不動（外框幾何對彩色很敏感）。
用法：python uncovered_fill.py base=<輸入> out=<輸出>
"""
import collections, hashlib, json, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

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


def sides(g):
    c = np.array(g.minimum_rotated_rectangle.exterior.coords)[:4]
    a, b = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])
    return min(a, b), max(a, b)


def edge_dist(coords, W, H):
    return min(min(x, y, W - x, H - y) for x, y in coords)


def pts_of(g):
    return [[round(float(x), 2), round(float(y), 2)] for x, y in list(g.exterior.coords)[:-1]]


class Img:
    def __init__(self, k):
        self.k = k
        self.mod = "EO" if "/EO/" in k else "IR"
        self.W, self.H = (1920, 1080) if self.mod == "EO" else (640, 512)
        p = os.path.join(ROOT, "9_30_test_set", *k.split("/"))
        self.gray = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
        self.fg = cv2.morphologyEx((self.gray > 12).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        self._img = None

    def img(self):
        if self._img is None:
            self._img = Q.imread(os.path.join(ROOT, "9_30_test_set", *self.k.split("/")))
        return self._img


def blobs(I, objs, skip=()):
    cov = np.zeros_like(I.fg)
    for i, o in enumerate(objs):
        if i not in skip:
            cv2.fillPoly(cov, [np.round(np.array(o["points"])).astype(np.int32)], 1)
    cov = cv2.dilate(cov, np.ones((5, 5), np.uint8))
    un = (I.fg & (1 - cov)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(un, 8)
    out = []
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a < 30:
            continue
        ys, xs = np.where(lab == i)
        r = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        out.append(dict(area=a, rect=cv2.boxPoints(r), fill=a / max(r[1][0] * r[1][1], 1), bbox=st[i, :4].tolist()))
    return out


def panel_size(P, objs, at, W, H):
    good = [i for i, o in enumerate(objs) if o["label"] != "crack" and len(o["points"]) == 4 and rectness(P[i]) >= 0.9
            and edge_dist(o["points"], W, H) > 2]
    if len(good) < 3:
        return None
    good.sort(key=lambda i: P[i].centroid.distance(at))
    return np.median([sides(P[i]) for i in good[:6]], 0)


def refine(I, nets, q, iters=1):
    q = order(np.asarray(q, float))
    for _ in range(iters):
        rs = [Q.refine(n, I.img(), [q.tolist()], iters=1)[0] for n in nets[I.mod]]
        q = order(sum(rs) / len(rs))
    return poly(q.tolist())


def max_ov(g, P, skip=()):
    return max([g.intersection(p).area / g.area for i, p in enumerate(P) if i not in skip and g.intersects(p)] or [0.0])


def process(I, objs, nets, st):
    W, H = I.W, I.H
    B = box(0, 0, W, H)
    objs = [dict(o) for o in objs]
    P = [poly(o["points"]) for o in objs]
    areas = [p.area for o, p in zip(objs, P) if o["label"] != "crack" and p.area > 0]
    if len(areas) < 3:
        return objs, []
    med, p75 = float(np.median(areas)), float(np.percentile(areas, 75))
    log = []
    # 1. 加寬
    for b in blobs(I, objs):
        g = Polygon(b["rect"])
        if b["fill"] < 0.7 or b["area"] < 0.05 * med:
            continue
        ps = panel_size(P, objs, g.centroid, W, H)
        if ps is None:
            continue
        bs = sides(g)
        if bs[0] > 0.5 * ps[0]:
            continue
        G = g.buffer(3)
        best = None
        for i, o in enumerate(objs):
            if o["label"] != "solar_panel" or not P[i].intersects(G):
                continue
            wi = sides(P[i])[0]
            U = P[i].union(g.buffer(2)).minimum_rotated_rectangle.intersection(B)
            if U.area <= 0:
                continue
            wu = sides(U)[0]
            if wi < 0.95 * ps[0] and wu <= 1.15 * ps[0] and rectness(U) >= 0.9 and max_ov(U, P, skip=(i,)) <= 0.10 \
                    and U.area <= 1.3 * P[i].area + b["area"]:
                if best is None or wi < best[1]:
                    best = (i, wi, U)
        if best:
            i, _, U = best
            log.append(dict(op="widen", key=I.k, old=objs[i]["points"], new=pts_of(U)))
            objs[i]["points"] = pts_of(U); P[i] = U; st["widen"] += 1
    # 2. 碎片群
    # 碰邊也算（test_117 的碎片群就在影像左緣）；單獨的截斷角落不會 3 個連成一群
    tiny = [i for i, o in enumerate(objs) if o["label"] == "solar_panel" and P[i].area < 0.25 * p75]
    if len(tiny) >= 3:
        groups, seen = [], set()
        for i in tiny:
            if i in seen:
                continue
            grp, stack = [], [i]
            while stack:
                x = stack.pop()
                if x in seen:
                    continue
                seen.add(x); grp.append(x)
                stack += [y for y in tiny if y not in seen and P[x].buffer(3).intersects(P[y])]
            if len(grp) >= 3:
                groups.append(grp)
        drop = set()
        for grp in groups:
            un = [Polygon(b["rect"]) for b in blobs(I, objs) if Polygon(b["rect"]).buffer(3).intersects(unary_union([P[x] for x in grp]))]
            U = unary_union([P[x] for x in grp] + un)
            seed = np.array(U.minimum_rotated_rectangle.exterior.coords)[:4]
            g = refine(I, nets, seed).intersection(B)
            # 新框幾乎蓋住（≥ 70%）的其他框一起併入（test_117：12 個碎片 + 1 個不完整框）；面積基準 = 附近不是碎片的正常框
            absorb = {x for x in range(len(P)) if x not in grp and objs[x]["label"] == "solar_panel" and P[x].area > 0
                      and g.intersection(P[x]).area >= 0.7 * P[x].area}
            big = sorted((x for x in range(len(P)) if x not in grp and x not in absorb and objs[x]["label"] != "crack"
                          and len(objs[x]["points"]) == 4 and rectness(P[x]) >= 0.9 and P[x].area >= 0.25 * p75),
                         key=lambda x: P[x].distance(g))[:6]
            ref_a = float(np.median([P[x].area for x in big])) if big else p75
            if 0.4 * ref_a <= g.area <= 1.5 * ref_a and rectness(g) >= 0.85 and max_ov(g, P, skip=set(grp) | absorb) <= 0.15:
                drop |= set(grp) | absorb
                objs.append({"label": "solar_panel", "points": pts_of(g)}); P.append(g)
                log.append(dict(op="cluster", key=I.k, dropped=len(grp), new=pts_of(g))); st["cluster"] += 1
        if drop:
            objs = [o for i, o in enumerate(objs) if i not in drop]; P = [p for i, p in enumerate(P) if i not in drop]
    # 3. 補框（覆蓋不算小框）
    small = {i for i, o in enumerate(objs) if o["label"] != "crack" and P[i].area < 0.25 * p75}
    for b in blobs(I, objs, skip=small):
        g0 = Polygon(b["rect"])
        if b["fill"] < 0.7:
            continue
        x, y, w, h = b["bbox"]
        edge = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
        ps = panel_size(P, objs, g0.centroid, W, H)
        if ps is None:
            continue
        if edge:
            # 碰邊：一律要求「沿影像邊那一邊 = 面板長邊或短邊 ±15%」（11/21：上緣細長條橫跨好幾片 → 不能補成一個長框）
            along = w if (y <= 1 or y + h >= H - 1) and not (x <= 1 or x + w >= W - 1) else                 h if (x <= 1 or x + w >= W - 1) and not (y <= 1 or y + h >= H - 1) else max(w, h)
            ok = b["area"] >= 0.1 * med and any(abs(along / s_ - 1) <= 0.15 for s_ in ps)
        else:
            # 內部：面積 ≥ 0.5 倍中位，而且不是細縫（短邊 ≥ 0.5 倍面板短邊）
            ok = b["area"] >= 0.5 * med and sides(g0)[0] >= 0.5 * ps[0]
        if not ok:
            continue
        seed = np.array(g0.buffer(2, join_style=2).minimum_rotated_rectangle.exterior.coords)[:4]
        s0 = poly(order(seed).tolist()).intersection(B)
        g = refine(I, nets, seed).intersection(B)
        if g.area <= 0 or g.intersection(s0).area / g.union(s0).area < 0.7:
            g = s0
        if g.area <= 0 or max_ov(g, P, skip=small) > 0.15:
            continue
        objs.append({"label": "solar_panel", "points": pts_of(g)}); P.append(g)
        log.append(dict(op="add", key=I.k, new=pts_of(g))); st["add"] += 1
    # 4. 碎片
    drop = set()
    for i, o in enumerate(objs):
        if o["label"] != "solar_panel" or P[i].area <= 0 or P[i].area >= 0.3 * p75:
            continue
        # FRAG_ANY（11/19，OBB 流程用）：容器也可以是 hotspot 框（OBB 會把二極體亮帶另外框成一片，疊在 hotspot 面板裡）
        cont = ("solar_panel", "hotspot") if FRAG_ANY[0] else ("solar_panel",)
        if any(j != i and j not in drop and objs[j]["label"] in cont and P[j].area > P[i].area
               and P[i].intersection(P[j]).area >= 0.85 * P[i].area for j in range(len(objs))):
            drop.add(i)
    if drop:
        log.append(dict(op="frag", key=I.k, dropped=len(drop))); st["frag"] += len(drop)
        objs = [o for i, o in enumerate(objs) if i not in drop]
    return objs, log


def main(base, out):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    nets = {m: [Q.load_net(m, t) for t in TAGS] for m in ("EO", "IR")}
    st = collections.Counter(); changes = []
    for k in sorted(S):
        if kinds[k].startswith("IRcol"):
            continue
        new, log = process(Img(k), S[k], nets, st)
        if log:
            S[k] = new; changes += log
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "uncovered_fill_changes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), "images", len({c["key"] for c in changes}),
          "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


FRAG_ANY = [False]

if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    FRAG_ANY[0] = o.get("frag_any", "0") == "1"
    main(o["base"], o["out"])
