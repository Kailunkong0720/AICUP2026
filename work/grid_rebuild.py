# -*- coding: utf-8 -*-
"""整區亂框的格子複製重建（11/17，使用者選「修 Private 亂框」；接 garble_fix.py 沒修到的 test_553 / test_602 等）。
目標框（solar_panel，hotspot 不動）：
  - 陣列內部的亂框：凹多邊形、矩形度 < .85、非裁切造成的多點（同 garble_scan）
  - 碰影像邊但明顯錯的：面積 > 1.6 倍鄰近中位，或和 ≥ 2 個其他框各重疊 > 15%
做法（每張圖，2 輪）：
  1. 正常框 = 4 點、矩形度 ≥ .9、不是目標；由相鄰關係（右鄰 / 下鄰）得到每片的行、列平移向量（沒有的借最近一片的）
  2. 候選格 = 正常框 ± 行 / 列向量；只留重心落在目標框聯集內的；重心相近的合併（角點平均）
  3. 三尺寸四角模型修正 1 次；採用條件：面積 0.75～1.3 倍鄰近中位、矩形度 ≥ .9、和正常框 / 已採用新格重疊 ≤ 15%、
     框內 ≥ 85% 是前景（測試圖模組外塗黑）；碰影像邊的格子用未裁切的四邊形判斷大小，輸出時裁到影像內
  4. 目標框被（正常框 ∪ 新格）蓋住 ≥ 70% → 刪；否則保留，且和保留目標重疊 > 15% 的新格不加
輸出新提交檔 + grid_rebuild_changes.json（每張圖：刪了哪些、加了幾格）。
用法：python grid_rebuild.py base=submission_TC_cf2_gfix.json out=submission_TC_cf2_grid.json
"""
import collections, hashlib, json, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
import quad_refine as Q
from grid_smooth import order
from edge_share import pairs_of

TAGS = ("_sp", "_s192sp", "_s256sp")


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def rectness(g):
    return g.area / max(g.minimum_rotated_rectangle.area, 1e-9)


def targets_of(objs, P, W, H):
    t = set()
    areas = [g.area for g in P if g.area > 0]
    med = np.median(areas) if areas else 0
    for j, (o, g) in enumerate(zip(objs, P)):
        if o["label"] != "solar_panel" or g.area <= 0:
            continue
        pts = o["points"]
        edge = min(min(x, y, W - x, H - y) for x, y in pts) <= 1.5
        inner = [p for p in pts if min(p[0], p[1], W - p[0], H - p[1]) > 0.5]
        ov = [g.intersection(q).area / g.area for i, q in enumerate(P) if i != j and q.area > 0 and g.intersects(q)]
        spans = sum(v > 0.15 for v in ov) >= 2
        if not edge and (g.area / g.convex_hull.area < 0.97 or rectness(g) < 0.85 or (len(pts) > 4 and len(inner) > 4) or spans):
            t.add(j)
        elif edge and (g.area > 1.6 * med or spans):
            t.add(j)
    return t


def fg_frac(gray, q):
    m = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
    n = m.sum()
    return float(((gray > 12) & (m > 0)).sum() / n) if n else 0.0


AUTO_EXTRA = [False]


def rebuild(k, objs, img, nets, W, H, st, extra=()):
    P = [poly(o["points"]) for o in objs]
    T = targets_of(objs, P, W, H) | set(extra)    # extra：目視確認、自動條件抓不到的亂框（11/19）
    if AUTO_EXTRA[0] and T:
        # 11/21 auto_extra：亂框旁邊重疊 > 10%（較小者面積）的框也一起重建（F2 的公式，對全部影像自動套用）
        T |= {i for t in list(T) for i, q in enumerate(P) if i not in T and q.area > 0 and P[t].area > 0 and P[t].intersects(q)
              and P[t].intersection(q).area > 0.1 * min(P[t].area, q.area)}
    if not T:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    B = box(0, 0, W, H)
    good = [i for i, o in enumerate(objs) if i not in T and len(o["points"]) == 4 and P[i].area > 0 and rectness(P[i]) >= 0.9]
    if len(good) < 2:
        st["few good"] += 1
        return None
    zone = unary_union([P[j] for j in T]).buffer(2)
    goodQ = [order(objs[i]["points"]) for i in good]
    new = []                                   # 採用的新格（未裁切四邊形）
    for rnd in range(2):
        base = goodQ + new
        Qs = np.array(base)
        vec = collections.defaultdict(dict)
        for a, b, t in pairs_of(Qs):
            vec[a].setdefault(t, Qs[b].mean(0) - Qs[a].mean(0))
        C = Qs.mean(1)
        cands = []
        for a in range(len(Qs)):
            for t in ("R", "D"):
                if t in vec[a]:
                    v = vec[a][t]
                else:
                    have = [b for b in range(len(Qs)) if t in vec[b]]
                    if not have:
                        continue
                    v = vec[min(have, key=lambda b: ((C[b] - C[a]) ** 2).sum())][t]
                for s in (1, -1):
                    q = Qs[a] + s * v
                    if zone.contains(Polygon(q).centroid):
                        cands.append(q)
        # 合併重心相近的候選
        med_side = np.sqrt(np.median([Polygon(q).area for q in base]))
        clusters = []
        for q in cands:
            c = q.mean(0)
            for cl in clusters:
                if np.linalg.norm(cl[0] - c) < 0.35 * med_side:
                    cl[1].append(q); cl[0] = np.mean([x.mean(0) for x in cl[1]], 0); break
            else:
                clusters.append([c, [q]])
        added = 0
        for c, qs in clusters:
            init = np.mean(qs, 0)
            refs = [Q.refine(n, img, [init.tolist()], iters=1)[0] for n in nets]
            q = order(sum(refs) / len(refs))
            g = poly(q.tolist())
            near = sorted(base, key=lambda x: ((x.mean(0) - c) ** 2).sum())[:6]
            med_a = float(np.median([Polygon(x).area for x in near]))
            if not (0.75 * med_a <= g.area <= 1.3 * med_a and rectness(g) >= 0.9):
                st["cand bad size/shape"] += 1; continue
            gc = g.intersection(B)
            if gc.area < 0.3 * g.area or fg_frac(gray, q) < 0.85 * (gc.area / g.area):
                st["cand off foreground"] += 1; continue
            others = [P[i] for i in good] + [poly(x.tolist()) for x in new]
            if any(gc.intersection(o).area > 0.15 * gc.area for o in others if gc.intersects(o)):
                st["cand overlaps"] += 1; continue
            new.append(q); added += 1
        if not added:
            break
    if not new:
        st["no new cells"] += 1
        return None
    newP = [poly(q.tolist()).intersection(B) for q in new]
    cover_u = unary_union([P[i] for i in good] + newP)
    removed = [j for j in T if P[j].intersection(cover_u).area >= 0.7 * P[j].area]
    kept = [j for j in T if j not in removed]
    final_new = [g for g in newP if not any(g.intersection(P[j]).area > 0.15 * g.area for j in kept)]
    if not final_new:
        st["new cells clash with kept targets"] += 1
        return None
    out = [o for i, o in enumerate(objs) if i not in removed]
    for g in final_new:
        out.append({"label": "solar_panel", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in list(g.exterior.coords)[:-1]]})
    st["images changed"] += 1; st["removed"] += len(removed); st["added"] += len(final_new); st["targets kept"] += len(kept)
    return out, dict(key=k, targets=sorted(T), removed=sorted(removed), kept=sorted(kept), added=len(final_new))


def main(base, out, extra=None, only=False):
    """extra：{影像: [框索引]} 額外的重建目標；only=True 時只處理 extra 列出的影像（11/19 加，預設行為不變）。"""
    extra = extra or {}
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    nets = {m: [Q.load_net(m, t) for t in TAGS] for m in ("EO", "IR")}
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    st = collections.Counter(); changes = []
    for k in sorted(S):
        if kinds[k].startswith("IRcol"):
            continue                                   # 彩色外框不動（11/1 起關閉）
        mod = "EO" if "/EO/" in k else "IR"
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        P = [poly(o["points"]) for o in S[k]]
        if only and k not in extra:
            continue
        if not targets_of(S[k], P, W, H) and k not in extra:
            continue
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        r = rebuild(k, S[k], img, nets[mod], W, H, st, extra.get(k, ()))
        if r:
            S[k] = r[0]; r[1]["kind"] = kinds[k]; changes.append(r[1])
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "grid_rebuild_changes.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(dict(st))
    print(collections.Counter(c["kind"] for c in changes))
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    # extra=test_004:8,9;test_194:17,18（IR / EO 由檔名在 base 裡找）
    ex = {}
    for part in filter(None, o.get("extra", "").split(";")):
        name, js = part.split(":")
        ex[name] = [int(x) for x in js.split(",")]
    if ex:
        S0 = json.load(open(os.path.join(ROOT, o.get("base", "submission_TC_cf2_gfix.json")), encoding="utf-8"))
        ex = {k: v for name, v in ex.items() for k in S0 if k.endswith("/" + name + ".jpg") and "/" + o.get("mod", "IR") + "/" in k}
    AUTO_EXTRA[0] = o.get("auto_extra", "0") == "1"
    main(o.get("base", "submission_TC_cf2_gfix.json"), o["out"], ex, o.get("only", "0") == "1")
