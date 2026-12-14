# -*- coding: utf-8 -*-
"""方法 K：斜拍陣列的整區亂框，用「指定參考框 + 行列向量」重建格子（11/21）。
grid_rebuild 自動推行列向量，在斜拍、正常框很少的近拍圖會失敗；這裡每張圖手動指定（逐張看過整張圖）：
  參考框 ref、行向量 u = 重心[u1] − 重心[u0]、列向量 v = 重心[v1] − 重心[v0]、要刪的亂框 drop、格子範圍 a × b。
格子 = ref 四邊形 + a·u + b·v。候選條件：在影像內的部分 ≥ 25%（允許碰邊截斷）、其中前景（亮度 > 12）≥ 80%、
  和留下的框重疊 ≤ 15%、重心不在留下的框裡。三尺寸四角模型修正 2 次 → 裁到影像內；
  採用條件：矩形度 ≥ .85、和格子 IoU ≥ 0.6（沒有被拉走）、和留下的框 / 已採用新格重疊 ≤ 15%。
  亂框被（留下的框 ∪ 新格）蓋住 ≥ 70% 才刪，否則保留。
用法：python lattice_fill.py base=FINAL_submission_FGHIJ.json out=submission_K_lattice.json
"""
import hashlib, json, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
sys.path.insert(0, HERE)
import quad_refine as Q
from grid_smooth import order

TAGS = ("_sp", "_s192sp", "_s256sp")
# 索引是 FINAL_submission_FGHIJ.json 的物件順序
SPECS = [
    # test_072：框 4 斜蓋住 3 片（面積 3 倍）；1 是右上角的正確面板，2 在它下面，5 在 2 的左邊
    dict(key="test/IR/image/test_072.jpg", ref=1, u=(2, 5), v=(1, 2), drop=[4], a=range(0, 4), b=range(-1, 4)),
    # test_553：右上角 12 / 15 / 18 亂框（18 面積 2.4 片）；4 → 7 是同一排，19 在 7 上面
    dict(key="test/IR/image/test_553.jpg", ref=4, u=(4, 7), v=(19, 7), drop=[12, 15, 18], a=range(-1, 4), b=range(-2, 1)),
    # test_172 下方陣列：4 和 20 重疊（重複、11 點）；14 → 13 同一排，20 在 14 下面
    dict(key="test/IR/image/test_172.jpg", ref=14, u=(14, 13), v=(14, 20), drop=[4], a=range(-1, 2), b=range(0, 3)),
    # test_172 上方陣列：16 面積 1.5 片、10 點；17 → 0 同一排，17 在 18 下面
    dict(key="test/IR/image/test_172.jpg", ref=17, u=(17, 0), v=(18, 17), drop=[16], a=range(-2, 2), b=range(-2, 1)),
]


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def rectness(g):
    return g.area / max(g.minimum_rotated_rectangle.area, 1e-9)


def main(base, out):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    nets = {m: [Q.load_net(m, t) for t in TAGS] for m in ("EO", "IR")}
    changes = []
    # 同一張圖可能有多個 spec（不同陣列）：依序處理，每個 spec 的索引都對原始 base（先收集要刪的，最後一起刪）
    by_key = {}
    for sp in SPECS:
        by_key.setdefault(sp["key"], []).append(sp)
    for k, specs in by_key.items():
        objs = S[k]; mod = "EO" if "/EO/" in k else "IR"
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        B = box(0, 0, W, H)
        gray = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_GRAYSCALE)
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        P = [poly(o["points"]) for o in objs]
        all_drop = sorted({d for sp in specs for d in sp["drop"]})
        kept = [P[i] for i in range(len(objs)) if i not in all_drop]
        new = []
        C = [np.array(p.centroid.coords[0]) for p in P]
        for sp in specs:
            R = order(objs[sp["ref"]]["points"]).astype(float)
            u = C[sp["u"][1]] - C[sp["u"][0]]; v = C[sp["v"][1]] - C[sp["v"][0]]
            for a in sp["a"]:
                for b in sp["b"]:
                    cell = R + a * u + b * v
                    g = Polygon(cell)
                    gi = g.intersection(B)
                    if gi.area < 0.25 * g.area:
                        continue
                    m = np.zeros(gray.shape, np.uint8); cv2.fillPoly(m, [np.round(cell).astype(np.int32)], 1)
                    fg = float(((gray > 12) & (m > 0)).sum() / max(m.sum(), 1))
                    if fg < 0.8:
                        continue
                    if any(q.contains(gi.centroid) for q in kept + new):
                        continue
                    if max([gi.intersection(q).area / gi.area for q in kept + new if gi.intersects(q)] or [0.0]) > 0.15:
                        continue
                    q = order(cell)
                    for _ in range(2):
                        rs = [Q.refine(n, img, [q.tolist()], iters=1)[0] for n in nets[mod]]
                        q = order(sum(rs) / len(rs))
                    r = poly(q.tolist()).intersection(B)
                    iou = r.intersection(gi).area / r.union(gi).area
                    ov = max([r.intersection(x).area / r.area for x in kept + new if r.intersects(x)] or [0.0])
                    if rectness(r) >= 0.85 and iou >= 0.6 and ov <= 0.15:
                        new.append(r)
        cover = unary_union(kept + new)
        really = [d for d in all_drop if P[d].intersection(cover).area >= 0.7 * P[d].area]
        res = [o for i, o in enumerate(objs) if i not in really]
        newpts = [[[round(float(x), 2), round(float(y), 2)] for x, y in list(g.exterior.coords)[:-1]] for g in new]
        res += [{"label": "solar_panel", "points": p} for p in newpts]
        print("%s：新格 %d、刪 %s（要刪 %s）" % (k.split("/")[-1], len(new), really, all_drop))
        S[k] = res
        changes.append(dict(key=k, dropped=[objs[i]["points"] for i in really], kept_targets=[d for d in all_drop if d not in really], new=newpts))
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "lattice_fill_changes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_FGHIJ.json"), o["out"])
