# -*- coding: utf-8 -*-
"""方法 E：掃描找到、逐張目視確認的面板級錯誤（11/18）。目標由兩個掃描產生，不看排行榜：
  - 局部尺寸掃描（相對最近 6 片正常框的面積比 > 2.6）→ test_117（EO 近拍）左中那片面板被框成 12 個電池格碎片 + 1 個不完整框
    （B 的碎片規則用「全圖中位面積」，這張圖一半以上是碎片 → 抓不到）；test_400（EO）底部右邊被影像下緣截斷的面板只框到一個小碎片。
  - 前景未覆蓋掃描（uncovered_scan.py）→ test_270、test_300（灰階近拍）各漏一片碰影像邊的面板。
做法（每個目標）：起始四邊形 →  三尺寸四角模型修正 2 次 → 裁到影像內；
  replace：刪掉指定框，起始 = 這些框 + 未覆蓋區的聯集最小外接矩形；
  copy   ：起始 = 指定框沿「from → to」兩框重心差平移一格（格子複製），並刪掉指定的碎片框；
  add    ：起始 = uncovered_scan 的未覆蓋區最小外接矩形。
採用條件：矩形度 ≥ .85、和留下的框重疊 ≤ 15%；新框 solar_panel。
用法：python targeted_fix.py base=submission_ABCD_holes.json out=submission_ABCDE_fix.json
"""
import collections, hashlib, json, os, sys
import numpy as np
from shapely.geometry import Polygon, MultiPoint, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
sys.path.insert(0, HERE)
import quad_refine as Q
from grid_smooth import order

TAGS = ("_sp", "_s192sp", "_s256sp")
# 索引是 base 檔（submission_ABCD_holes.json）裡的物件順序
OPS = [
    dict(key="test/EO/image/test_117.jpg", op="replace", drop=list(range(7, 20)), uncovered=True),
    dict(key="test/EO/image/test_400.jpg", op="copy", src=2, frm=0, to=1, drop=[3]),
    dict(key="test/IR/image/test_270.jpg", op="add"),
    dict(key="test/IR/image/test_300.jpg", op="add"),
]


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def rectness(g):
    return g.area / max(g.minimum_rotated_rectangle.area, 1e-9)


def main(base, out):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    unc = collections.defaultdict(list)
    for c in json.load(open(os.path.join(HERE, "uncovered_scan.json"), encoding="utf-8")):
        unc[c["key"]].append(Polygon(c["rect"]))
    nets = {m: [Q.load_net(m, t) for t in TAGS] for m in ("EO", "IR")}
    changes = []
    for t in OPS:
        k = t["key"]; objs = S[k]; mod = "EO" if "/EO/" in k else "IR"
        W, H = (1920, 1080) if mod == "EO" else (640, 512)
        drop = set(t.get("drop", []))
        if t["op"] == "replace":
            parts = [poly(objs[i]["points"]) for i in drop] + (unc[k] if t.get("uncovered") else [])
            seed = np.array(unary_union(parts).minimum_rotated_rectangle.exterior.coords)[:4]
        elif t["op"] == "copy":
            sh = np.mean(objs[t["to"]]["points"], 0) - np.mean(objs[t["frm"]]["points"], 0)
            seed = np.array(objs[t["src"]]["points"], float)
            seed = seed + sh if len(seed) == 4 else np.array(poly(seed).minimum_rotated_rectangle.exterior.coords)[:4] + sh
        else:
            seed = np.array(max(unc[k], key=lambda g: g.area).exterior.coords)[:4]
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        q = order(seed)
        for _ in range(2):
            rs = [Q.refine(n, img, [q.tolist()], iters=1)[0] for n in nets[mod]]
            q = order(sum(rs) / len(rs))
        g = poly(q.tolist())
        keep = [o for i, o in enumerate(objs) if i not in drop]
        ov = max([g.intersection(poly(o["points"])).area / g.area for o in keep if g.intersects(poly(o["points"]))] or [0.0])
        g = g.intersection(box(0, 0, W, H))
        ok = rectness(g) >= 0.85 and ov <= 0.15
        print("%s %s：刪 %d 個框、新框矩形度 %.3f、重疊 %.3f → %s" % (k.split("/")[-1], t["op"], len(drop), rectness(g), ov, "採用" if ok else "不採用"))
        if not ok:
            continue
        pts = [[round(float(x), 2), round(float(y), 2)] for x, y in list(g.exterior.coords)[:-1]]
        S[k] = keep + [{"label": "solar_panel", "points": pts}]
        changes.append(dict(key=k, op=t["op"], dropped=[objs[i]["points"] for i in sorted(drop)], new=pts))
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "targeted_fix_changes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "submission_ABCD_holes.json"), o["out"])
