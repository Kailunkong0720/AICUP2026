# -*- coding: utf-8 -*-
"""亂框重建（11/17，使用者指出 test_553 / test_602 的五邊形、六邊形框）。
對 garble_interior.json 的框（陣列內部的月牙 / D 形 / 跨格框）加上 extra= 指定的框（碰邊但明顯跨多片，例如 553#18、602#8）：
  1. 鄰居：同圖形狀正常的 4 點框（矩形度 ≥ 0.9）中離它最近的 6 片 → 中位寬、高、角度
  2. 起始框：亂框的最小外接矩形；面積不在鄰居中位的 0.7～1.4 倍時，改用鄰居中位尺寸 / 角度、放在亂框重心
  3. 三尺寸四角模型（EO / IR 各自的 _sp,_s192sp,_s256sp）平均，修正 2 次
  4. 採用：面積 0.75～1.3 倍鄰居中位、矩形度 ≥ 0.9、和其他框重疊 ≤ 15%；否則保留原框
輸出新提交檔（只換被採用的框，類別 / 理由 / 順序不變）與 garble_fix_changes.json（給目視檢查）。
用法：python garble_fix.py base=FINAL_submission_IRsp3_clip_cf2.json out=submission_TC_cf2_gfix.json [extra=test_553:18,test_602:8]
"""
import collections, hashlib, json, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
import quad_refine as Q
from grid_smooth import order

TAGS = ("_sp", "_s192sp", "_s256sp")


def rect_of(p):
    (cx, cy), (w, h), a = cv2.minAreaRect(np.asarray(p, np.float32))
    return cx, cy, w, h, a


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def rectness(g):
    return g.area / max(g.minimum_rotated_rectangle.area, 1e-9)


def main(base, out, extra=""):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    targets = collections.defaultdict(set)
    # 11/21：目標 = garble_scan.py 的 garble_cases.json 中「沒有頂點離影像邊 ≤ 1.5 px」的框（= 原本臨時篩出的
    # garble_interior.json，逐筆相同）；寫進程式以便重現。extra 預設空（不再指定個別影像）。
    for c in json.load(open(os.path.join(HERE, "garble_cases.json"), encoding="utf-8")):
        W, H = (1920, 1080) if "/EO/" in c["key"] else (640, 512)
        if c["label"] == "solar_panel" and not any(min(x, y, W - x, H - y) <= 1.5 for x, y in S[c["key"]][c["j"]]["points"]):
            targets[c["key"]].add(c["j"])          # hotspot 框不動（選片不改）
    for e in [x for x in extra.split(",") if x]:
        name, j = e.split(":")
        k = [kk for kk in S if kk.endswith("/%s.jpg" % name) and "/IR/" in kk]
        targets[k[0]].add(int(j))
    nets = {m: [Q.load_net(m, t) for t in TAGS] for m in ("EO", "IR")}
    changes = []; st = collections.Counter()
    for k, js in sorted(targets.items()):
        mod = "EO" if "/EO/" in k else "IR"
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        objs = S[k]
        G = [poly(o["points"]) for o in objs]
        normal = [i for i, o in enumerate(objs) if i not in js and len(o["points"]) == 4 and G[i].area > 0 and rectness(G[i]) >= 0.9]
        if len(normal) < 3:
            st["few neighbours"] += len(js); continue
        NC = np.array([G[i].centroid.coords[0] for i in normal])
        for j in sorted(js):
            c = np.array(G[j].centroid.coords[0])
            near = [normal[i] for i in np.argsort(((NC - c) ** 2).sum(1))[:6]]
            R = [rect_of(objs[i]["points"]) for i in near]
            areas = [G[i].area for i in near]; med_a = float(np.median(areas))
            cx, cy, w, h, a = rect_of(objs[j]["points"])
            if not (0.7 * med_a <= w * h <= 1.4 * med_a):
                # 用鄰居中位的尺寸與角度（取和亂框長邊方向一致的那組）
                i0 = int(np.argsort([abs(x - med_a) for x in areas])[0])
                _, _, w, h, a = R[i0]
                cx, cy = c
            init = cv2.boxPoints(((cx, cy), (w, h), a)).astype(np.float64)
            refs = [Q.refine(n, img, [init.tolist()], iters=2)[0] for n in nets[mod]]
            q = order(sum(refs) / len(refs))
            g = poly(q.tolist())
            others = [G[i] for i in range(len(objs)) if i != j and i not in js]
            ov = max([g.intersection(o).area / g.area for o in others if g.intersects(o)] or [0.0])
            ok = 0.75 * med_a <= g.area <= 1.3 * med_a and rectness(g) >= 0.9 and ov <= 0.15
            st["accepted" if ok else "rejected"] += 1
            changes.append(dict(key=k, j=j, ok=bool(ok), old=objs[j]["points"], new=[[round(float(x), 2), round(float(y), 2)] for x, y in q],
                                area_ratio=round(g.area / med_a, 3), rect=round(rectness(g), 3), overlap=round(ov, 3)))
    for ch in changes:
        if ch["ok"]:
            S[ch["key"]][ch["j"]] = dict(S[ch["key"]][ch["j"]], points=ch["new"])
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(changes, open(os.path.join(HERE, "garble_fix_changes.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_IRsp3_clip_cf2.json"), o["out"], o.get("extra", ""))
