# -*- coding: utf-8 -*-
"""塗黑遮罩本身有沒有 hotspot 的訊號（11/5）。
主辦單位依標註外框塗黑，所以遮罩的形狀帶著標註的資訊。如果 hotspot 的框和一般面板的框來源不同（例如人工畫 vs 自動簡化成 4 點），
被標成 hotspot 的面板，周圍的黑縫、框的大小與歪斜可能就不一樣，而且這和熱像內容無關，彩色與灰階都適用。
  train  訓練集 GT：hotspot vs 同圖 solar_panel 的框形狀（點數、相對面積、矩形度、歪斜、四周黑縫），依場景看 AUC
  test   測試彩色：用面板周圍的黑縫特徵，看已知真 / 假的 AUC 與換片篩選（和隨機比）
用法：python mask_hot.py train | test
"""
import collections, glob, json, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
TRAIN = os.path.join(ROOT, "9_16_train_set", "train")
NAMES = ["n_pts", "area_rel", "rect", "skew", "aspect_rel", "gapL", "gapR", "gapT", "gapB", "gap_min", "gap_mean", "dark_ring", "inner_edge"]


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def P(p):
    q = Polygon(p)
    return q if q.is_valid else q.buffer(0)


def side_profile(mc, q):
    """四邊往外 0～4 px 的最大值影像平均 → 回傳每邊「最暗處」（越小代表黑縫越乾淨）與黑縫寬度。"""
    r = cv2.minAreaRect(np.asarray(q, np.float32))
    box = cv2.boxPoints(r).astype(np.float64)
    c = box.mean(0)
    box = box[np.argsort(np.arctan2(box[:, 1] - c[1], box[:, 0] - c[0]))]
    box = np.roll(box, -int(np.argmin(box.sum(1))), 0)     # TL, TR, BR, BL
    edges = [(box[3], box[0]), (box[1], box[2]), (box[0], box[1]), (box[2], box[3])]   # L, R, T, B（各邊方向）
    H, W = mc.shape
    mins, widths = [], []
    for a, b in edges:
        m = (a + b) / 2
        n = m - c; n = n / (np.linalg.norm(n) + 1e-9)
        vals = []
        for d in np.arange(-2, 4.01, .5):
            pts = [a + t * (b - a) + d * n for t in np.linspace(.2, .8, 9)]
            v = [mc[int(np.clip(round(p[1]), 0, H - 1)), int(np.clip(round(p[0]), 0, W - 1))] for p in pts]
            vals.append(float(np.median(v)))
        vals = np.array(vals)
        mins.append(vals.min()); widths.append(float((vals < 30).sum()) * .5)
    return mins, widths


def features(mc, polys):
    """polys：這張圖所有框。回傳每片面板的形狀 + 黑縫特徵。"""
    Q = [P(p) for p in polys]
    A = np.array([q.area for q in Q]); C = np.array([[q.centroid.x, q.centroid.y] for q in Q])
    sz = np.array([sorted(cv2.minAreaRect(np.asarray(p, np.float32))[1]) for p in polys])
    ang = np.array([cv2.minAreaRect(np.asarray(p, np.float32))[2] % 90 for p in polys])
    out = []
    for i, p in enumerate(polys):
        nn = np.argsort(np.linalg.norm(C - C[i], axis=1))[1:9]
        if len(nn) == 0:
            out.append([0.0] * len(NAMES)); continue
        rect = A[i] / max(Q[i].minimum_rotated_rectangle.area, 1e-6)
        d = ang[i] - np.median(ang[nn]); d = (d + 45) % 90 - 45
        asp = (sz[i, 1] / max(sz[i, 0], 1e-6)) / max(np.median(sz[nn, 1] / np.maximum(sz[nn, 0], 1e-6)), 1e-6)
        mins, widths = side_profile(mc, p)
        ring = np.mean(mins)
        out.append([len(p), A[i] / max(np.median(A[nn]), 1e-6), rect, abs(d), asp, *widths, min(widths), float(np.mean(widths)), ring, float(np.std(mins))])
    return np.array(out, np.float32)


def auc(y, s):
    from hotspot_cls import auc as a
    return a(np.asarray(y, int), np.asarray(s, float))


def run_train():
    import csv
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    rows, ys, gs = [], [], []
    pts_h, pts_s = collections.Counter(), collections.Counter()
    for f in sorted(glob.glob(os.path.join(TRAIN, "IR", "label", "*.json"))):
        i = os.path.basename(f)[:-5]
        sh = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        lab = [s["label"] for s in sh]
        if "hotspot" not in lab or len(sh) < 4:
            continue
        mc = imread(os.path.join(TRAIN, "IR", "image", i + ".jpg")).max(2)
        F = features(mc, [s["points"] for s in sh])
        for s, x in zip(sh, F):
            (pts_h if s["label"] == "hotspot" else pts_s)[min(len(s["points"]), 8)] += 1
            rows.append(x); ys.append(s["label"] == "hotspot"); gs.append(grp.get(i, "?"))
    X, y, g = np.array(rows), np.array(ys), np.array(gs)
    print("有 hotspot 的圖：%d 片面板、hotspot %d；點數分布 hotspot %s｜solar %s" % (len(y), y.sum(), sorted(pts_h.items()), sorted(pts_s.items())))
    print("%-11s %-7s %s" % ("特徵", "全部", "各場景（hotspot ≥ 10）"))
    gg = [a for a in sorted(set(g)) if y[g == a].sum() >= 10]
    for j, n in enumerate(NAMES):
        print("%-11s %.3f  %s" % (n, auc(y, X[:, j]), "  ".join("%s %.3f" % (a, auc(y[g == a], X[g == a, j])) for a in gg)))


def run_test():
    import color_pu as CP
    I = CP.base_info(); keys, by, mrank = I["keys"], I["by"], I["mrank"]
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_colqR.json"), encoding="utf-8"))
    base = json.load(open(os.path.join(ROOT, "FINAL_submission_regrid_all.json"), encoding="utf-8"))
    idx = {kj: n for n, kj in enumerate(keys)}
    X = np.zeros((len(keys), len(NAMES)), np.float32); seen = np.zeros(len(keys), bool)
    d = I["d"]
    for k, js in by.items():
        mc = imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))).max(2)
        allj = [j for j, o in enumerate(d[k]) if o.get("color")]
        F = features(mc, [d[k][j]["points"] for j in allj])
        pos = {j: n for n, j in enumerate(allj)}
        for j in js:
            X[idx[(k, j)]] = F[pos[j]]; seen[idx[(k, j)]] = True
    np.savez_compressed(os.path.join(HERE, "side_mask_hot_feat.npz"), X=X)
    kf = set().union(*[f for f, _ in I["groups"].values()]); kt = set().union(*[t for _, t in I["groups"].values()])
    lab = kt ^ kf
    print("已知面板 AUC（名次 600～1400 / 790～1400），高 = 真 hotspot 特徵值較大；隨機基準約 0.56 / 0.60")
    for j, n in enumerate(NAMES):
        row = []
        for lo, hi in ((600, 1400), (790, 1400)):
            jj = [idx[x] for x in lab if x in idx and lo <= mrank[idx[x]] <= hi]
            yy = np.array([keys[i] in kt for i in jj], int); row.append("%.3f" % auc(yy, X[jj, j]))
        print("%-11s %s" % (n, "  ".join(row)))
    rnd = []
    for sd in range(20):
        sw = CP.swap_screen(I, np.random.RandomState(sd).rand(len(keys)))
        a, b = {x for _, x in sw}, {x for x, _ in sw}; rnd.append((len(a & kf), len(a & kt), len(b & kt), len(b & kf)))
    r = np.mean(rnd, 0); print("隨機×20 淨 TP %+.1f" % (.1 * r[0] + .45 * r[1] - .45 * r[2] - .1 * r[3]))
    for j, n in enumerate(NAMES):
        for sign in (1, -1):
            sw = CP.swap_screen(I, sign * X[:, j]); a, b = {x for _, x in sw}, {x for x, _ in sw}
            net = .1 * len(a & kf) + .45 * len(a & kt) - .45 * len(b & kt) - .1 * len(b & kf)
            print("  %-11s %+d：換 %2d 對，進假 %2d 進真 %2d；出真 %2d 出假 %2d｜淨 %+.1f" % (n, sign, len(sw), len(a & kf), len(a & kt), len(b & kt), len(b & kf), net))


if __name__ == "__main__":
    {"train": run_train, "test": run_test}[sys.argv[1]]()
