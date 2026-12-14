# -*- coding: utf-8 -*-
"""想法 B：彩色 IR 外框簡化成 4 點（11/5）。訓練集 G07～G12 的 GT 是自動標註「simplified=4points」；
若彩色 GT 也是同一流程，把我們的外框（YOLO + 前景只裁不擴）用 Douglas-Peucker 簡化到 4 點可能更貼近 GT。
只做幾何簡化，不用學習模型；面板面積幾乎不變。
用法：
  python color_simplify.py val    留出圖：正式流程外框（未經四角點修正）vs 簡化 4 點，分自動標註場景 / 人工標註場景
  python color_simplify.py build  → submission_TC_col4pt.json（基礎 FINAL_submission_quadENS3.json，只改彩色 IR）
"""
import os, sys, json, pickle, hashlib, collections
import numpy as np
import cv2
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))


def P(p):
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def simplify4(pts):
    """二分 epsilon，把多邊形簡化到 4 點；做不到或變化太大（IoU < 0.97）就回傳原多邊形。"""
    a = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    if len(a) <= 4:
        return pts
    lo, hi, best = 0.0, 40.0, None
    for _ in range(30):
        e = (lo + hi) / 2
        c = cv2.approxPolyDP(a, e, True)
        if len(c) > 4:
            lo = e
        else:
            hi = e
            if len(c) == 4:
                best = c
    if best is None:
        return pts
    q = best.reshape(-1, 2).tolist()
    A, B = P(pts), P(q)
    i = A.intersection(B).area
    return q if i / (A.area + B.area - i + 1e-9) >= 0.97 else pts


def val():
    from geom_fg_refine_val import poly_v2, THR, load_gt, imread
    from artifact_fix import artifacts
    from merge_fix import merge_image
    from overlap_fix import fix_image
    from ovfix_val import fg
    import official_metric as M
    g = {}
    import csv
    for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig")):
        g[r["frame_id"]] = r["group"]
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    acc = collections.defaultdict(lambda: np.zeros(4))
    for (m, i), objs in sorted(raw.items()):
        if m != "IR":
            continue
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], "IR")} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        img = imread(os.path.join(ROOT, "9_16_train_set", "train", "IR", "image", i + ".jpg"))
        f = fg(img, o0, "IR"); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
        f, _ = merge_image(f, 640, 512); f, _ = fix_image(f)
        G = [M.to_poly(x) for x in load_gt("IR", i)]
        grp = "auto(G07-G12)" if g.get(i) in ("G07", "G08", "G09", "G10", "G11", "G12") else "manual(G01-G06)"
        for name, pl in (("base", [o["points"] for o in f]), ("4pt", [simplify4(o["points"]) for o in f])):
            r, s = M.tiou_image([M.to_poly(p) for p in pl], G)
            acc[(grp, name)] += [r, s, len(G), len(pl)]
    f1 = lambda a: 2 * (a[0] / a[2]) * (a[1] / a[3]) / (a[0] / a[2] + a[1] / a[3])
    for grp in sorted({k for k, _ in acc}):
        print("%-16s 原外框 %.4f → 簡化 4 點 %.4f（GT %d）" % (grp, f1(acc[(grp, "base")]), f1(acc[(grp, "4pt")]), acc[(grp, "base")][2]))


def build(base="FINAL_submission_quadENS3.json", out="submission_TC_col4pt.json"):
    from build_fg_refined_submission import is_color
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    st = collections.Counter(); ious = []; npts = collections.Counter()
    for k in sorted(S):
        if "/IR/" not in k:
            continue
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        if not is_color(img):
            continue
        new = []
        for o in S[k]:
            npts[min(len(o["points"]), 9)] += 1
            q = simplify4(o["points"])
            if q is not o["points"] and len(q) == 4:
                st["simplified"] += 1
                A, B = P(o["points"]), P(q); i = A.intersection(B).area; ious.append(i / (A.area + B.area - i))
                new.append(dict(o, points=[[round(float(x), 2), round(float(y), 2)] for x, y in q]))
            else:
                st["kept"] += 1; new.append(o)
        S[k] = new
    p = os.path.join(ROOT, out)
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("彩色外框點數分布（9=9+）：%s" % dict(sorted(npts.items())))
    print("%s；和原外框 IoU 平均 %.4f、p5 %.4f → %s（SHA-256 %s）" % (dict(st), np.mean(ious), np.percentile(ious, 5), out,
          hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    val() if sys.argv[1] == "val" else build()
