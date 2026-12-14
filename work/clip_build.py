# -*- coding: utf-8 -*-
"""把所有外框裁到影像範圍內（11/14，Private 防護；11/7 clip_val.py 記下「定案時再加」）。
依據：留出圖 GT 幾乎不超出影像（EO 6 / 2802、灰階 0）；clip_val 真實預測裁切 EO .97952 → .97952、密集 .97310 → .97312、近拍 .98467 → .98470（不傷害）。
測試集有被影像邊截斷的面板，框卻延伸到影像外（例如灰階近拍 test_085 第 7 片 44% 在影像外、test_043 第 21 片 39%）。
做法：多邊形 ∩ 影像矩形（不是把頂點夾到邊上，那會改變形狀）；完全在影像內的物件一個位元都不動；類別、理由、物件順序不變。
用法：python clip_build.py [base=FINAL_submission_IRsp3.json] out=submission_TC_IRsp3_clip.json
"""
import collections, hashlib, json, os, sys
from shapely.geometry import Polygon, box

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(base, out):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    st = collections.Counter(); big = []
    for k, objs in S.items():
        W, H = (1920, 1080) if "/EO/" in k else (640, 512)
        B = box(0, 0, W, H)
        for j, o in enumerate(objs):
            pts = o["points"]
            if all(0 <= x <= W and 0 <= y <= H for x, y in pts):
                continue
            p = Polygon(pts)
            p = p if p.is_valid else p.buffer(0)
            q = p.intersection(B)
            if q.geom_type != "Polygon" or q.area <= 0:
                st["skip"] += 1
                continue
            c = list(q.exterior.coords)[:-1]
            new = [[round(float(x), 2), round(float(y), 2)] for x, y in c]
            frac = 1 - q.area / p.area
            st["clipped " + ("EO" if "/EO/" in k else "IR") + " " + o["label"]] += 1
            if frac > 0.05:
                big.append("%s#%d %.0f%%" % (k.split("/")[-1], j, 100 * frac))
            objs[j] = dict(o, points=new)
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st))
    print("影像外面積 > 5%%：%s" % big)
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_IRsp3.json"), o["out"])
