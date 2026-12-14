# -*- coding: utf-8 -*-
"""重複框 / 碎片框統計（10/29）。
官方規則：同一個 GT 上多個預測只保留 s(p) 最高者，其餘記 0 但計入分母；沒和任何 GT 重疊的碎片框也記 0。
統計最終檔各類影像（EO / IR 彩色 / 灰階近拍 / 灰階密集）：
  重複：同類別兩個框 IoU ≥ 0.3，或小框 ≥ 70% 落在大框內
  碎片：面積 < 同圖面板中位數 0.25 倍、且不貼影像邊緣
用法：python dup_check.py [file=FINAL_submission_irgrid.json]
"""
import json, os, sys, collections
import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def P(p):
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def main(fname):
    S = json.load(open(os.path.join(ROOT, fname), encoding="utf-8"))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    st = collections.defaultdict(lambda: [0, 0, 0, collections.Counter()])
    examples = collections.defaultdict(list)
    for k, v in S.items():
        mod = k.split("/")[1]
        W, Hh = (1920, 1080) if mod == "EO" else (640, 512)
        if mod == "IR":
            col = any(o.get("color") for o in d.get(k, []))
            n = sum(1 for o in v if o["label"] in ("solar_panel", "hotspot"))
            grp = "IR_color" if col else ("IR_dense" if n >= 60 else "IR_close")
        else:
            grp = "EO"
        polys = [P(o["points"]) for o in v]
        areas = np.array([p.area for p in polys])
        med = float(np.median(areas)) if len(areas) else 0
        s = st[grp]; s[0] += len(v)
        tree = STRtree(polys)
        seen = set()
        for i, p in enumerate(polys):
            for j in tree.query(p):
                j = int(j)
                if j <= i or v[i]["label"] != v[j]["label"] or (i, j) in seen:
                    continue
                q = polys[j]; inter = p.intersection(q).area
                if inter <= 0:
                    continue
                iou = inter / (p.area + q.area - inter)
                small = min(p.area, q.area)
                if iou >= 0.3 or inter >= 0.7 * small:
                    seen.add((i, j)); s[1] += 1; s[3][v[i]["label"]] += 1
                    if len(examples[grp]) < 6:
                        examples[grp].append((k.split("/")[-1][:-4], i, j, v[i]["label"], round(iou, 2), round(inter / small, 2)))
        for i, p in enumerate(polys):
            xy = np.asarray(p.exterior.coords) if p.geom_type == "Polygon" else np.zeros((1, 2))
            border = xy[:, 0].min() <= 3 or xy[:, 1].min() <= 3 or xy[:, 0].max() >= W - 4 or xy[:, 1].max() >= Hh - 4
            if med > 0 and areas[i] < 0.25 * med and not border:
                s[2] += 1
    print("%-9s %7s %7s %7s  %s" % ("類別", "物件", "重複對", "碎片", "重複對的標籤"))
    for g, (n, dup, frag, lab) in sorted(st.items()):
        print("%-9s %7d %7d %7d  %s" % (g, n, dup, frag, dict(lab)))
    for g, ex in examples.items():
        print(g, ex)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("file", "FINAL_submission_irgrid.json"))
