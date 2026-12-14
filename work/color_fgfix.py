# -*- coding: utf-8 -*-
"""修正前景遮罩位移後，重做彩色 IR 外框裁切（11/5）。
Bug：fg_refine.foreground 用 2×2 核做 cv2.MORPH_OPEN。OpenCV 的 erode / dilate 對偶數核用同一個錨點，結果整個遮罩往右下移 1 px（已用合成矩形確認）。
所以前景裁切時左 / 上邊被多切 1 px、右 / 下邊少切 1 px。灰階與 EO 之後過四角點模型（對著 GT 訓練）修回來了；彩色沒過，偏差一直留在最終檔。
用法：
  python color_fgfix.py sim     在模擬彩色圖（留出灰階圖 + 測試調色盤 + 遮背景 + JPEG 4:2:0）比較：舊裁切 vs 修正遮罩 + 各留邊，官方 TIoU 與四邊相對遮罩的位置
  python color_fgfix.py real    真實彩色測試圖：各留邊的四邊位置、面積變化（和 GT 目標比）
  python color_fgfix.py build pad=0 [base=FINAL_submission_regrid_all.json] [out=submission_TC_colfix.json]  只換彩色影像的外框，其他一個位元都不動
"""
import collections, glob, hashlib, json, os, pickle, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
import fg_refine
from fg_refine import refine_image
from build_fg_refined_submission import imread, is_color, poly
from shapely.geometry import Polygon

OLD_FG = fg_refine.foreground
BASE = os.path.join(ROOT, "repro", "inputs", "submission_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json")


def fixed_foreground(img_bgr, thr):
    """同樣去掉 JPEG 斑點，但 erode / dilate 用相反錨點，遮罩不會位移。"""
    m = (img_bgr.max(2) > thr).astype(np.uint8)
    k = np.ones((2, 2), np.uint8)
    return cv2.dilate(cv2.erode(m, k, anchor=(1, 1)), k, anchor=(0, 0)).astype(bool)


def trim(img, polys, pad, fixed=True):
    fg_refine.foreground = fixed_foreground if fixed else OLD_FG
    try:
        return refine_image(img, polys, None, thr=20, mode="clip", overlap="nearest", pad=pad, trim_only=True)
    finally:
        fg_refine.foreground = OLD_FG


def mask_region(img, thr=20):
    """修正後的前景 → 向量區域（輪廓在像素中心座標，含洞）。"""
    from shapely.ops import unary_union
    m = fixed_foreground(img, thr).astype(np.uint8)
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return Polygon()
    parts = []
    for i, c in enumerate(cnts):
        if hier[0][i][3] != -1 or len(c) < 3:
            continue
        holes = []
        j = hier[0][i][2]
        while j != -1:
            if len(cnts[j]) >= 3:
                holes.append(cnts[j].reshape(-1, 2))
            j = hier[0][j][0]
        p = Polygon(c.reshape(-1, 2), holes)
        parts.append(p if p.is_valid else p.buffer(0))
    return unary_union(parts)


def vector_trim(img, polys, d, e=(0, 0, 0, 0), region=None):
    """只動貼著黑背景的外側邊，面板之間的內側邊完全不碰（舊方法的留邊會連內側一起啃掉）。
    d：前景區域往內縮的距離（負 = 外擴）；e：裁切前先調整四邊 (L, R, T, B)。"""
    from edge_bias import shift_edges
    G = (mask_region(img) if region is None else region).buffer(-d, join_style=2)
    out = []
    for p in polys:
        q0 = poly(shift_edges(p, *e) if any(e) else p)
        q = q0.intersection(G)
        if q.is_empty or q.area <= 0:
            out.append(None); continue
        if q.geom_type != "Polygon":
            q = max(getattr(q, "geoms", [q]), key=lambda g: g.area)
            if q.geom_type != "Polygon":
                out.append(None); continue
        q = q.simplify(.3)
        xy = np.asarray(q.exterior.coords)[:-1]
        if len(xy) > 100:
            xy = xy[:: int(np.ceil(len(xy) / 100))]
        out.append([[round(float(x), 2), round(float(y), 2)] for x, y in xy])
    return out


def run_vec():
    """模擬彩色圖：向量裁切的內縮量、四邊調整（座標下降），和舊裁切比。"""
    import csv
    from simulate_color_mask_shift import palette_lut, encode, jpeg_quality
    from geom_fg_refine_val import poly_v2, THR, load_gt
    test = sorted(glob.glob(os.path.join(ROOT, "9_30_test_set", "test", "IR", "image", "*.jpg")))
    color_files = [f for f in test if is_color(imread(f))]
    qc = int(np.median([jpeg_quality(f) for f in color_files[:40]]))
    lut, (lo, hi) = palette_lut(color_files)
    ids = open(os.path.join(HERE, "val_ids.txt")).read().split()
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    sim, polys, reg = {}, {}, {}
    for i in ids:
        g = imread(os.path.join(ROOT, "9_16_train_set", "train", "IR", "image", i + ".jpg"))[..., 0].astype(np.float32)
        M_ = g > 20
        a, b = np.percentile(g[M_], [1, 99.5]) if M_.sum() > 100 else (0, 255)
        col = lut[np.clip((g - a) / (b - a + 1e-6) * (hi - lo) + lo, 0, 255).astype(np.uint8)]
        col[~M_] = 0
        sim[i] = encode(col, qc, 2); reg[i] = mask_region(sim[i])
        polys[i] = [p for p in (poly_v2(o["xy"], "IR") for o in raw[("IR", i)] if o["conf"] >= THR[o["label"]]) if p]
    gt = {i: load_gt("IR", i) for i in ids}
    sets = {"G02": [i for i in ids if grp.get(i) == "G02"], "近拍": [i for i in ids if grp.get(i) != "G02"], "全部": ids}

    def score(d, e=(0, 0, 0, 0)):
        pred = {i: vector_trim(sim[i], polys[i], d, e, reg[i]) for i in ids}
        return {k: f1({i: pred[i] for i in v}, {i: gt[i] for i in v}) for k, v in sets.items()}, pred
    old = {i: trim(sim[i], polys[i], .5, False) for i in ids}
    print("舊裁切 留邊 0.5：", {k: round(f1({i: old[i] for i in v}, {i: gt[i] for i in v}), 4) for k, v in sets.items()})
    for d in (-.5, -.25, 0, .25, .5, .75, 1, 1.25):
        s, pred = score(d)
        e, _ = edges((sim[i], [p for p in pred[i] if p is not None]) for i in sets["G02"])
        print("向量裁切 內縮 %+.2f：%s ｜G02 四邊 %s" % (d, {k: round(v, 4) for k, v in s.items()}, fmt(e)), flush=True)
    for name in ("全部", "近拍", "G02"):
        best_d, cur = 0.5, -1
        for d in (0, .25, .5, .75, 1):
            s, _ = score(d)
            if s[name] > cur:
                cur, best_d = s[name], d
        best = [0, 0, 0, 0]
        for rnd in range(2):
            for dim in range(4):
                for v in (-1.25, -1, -.75, -.5, -.25, 0, .25, .5, .75):
                    tr = list(best); tr[dim] = v
                    pred = {i: vector_trim(sim[i], polys[i], best_d, tr, reg[i]) for i in sets[name]}
                    x = f1(pred, {i: gt[i] for i in sets[name]})
                    if x > cur + 1e-5:
                        cur, best = x, tr
        print("%s 最佳：內縮 %.2f、四邊 (L,R,T,B) %s → %.4f" % (name, best_d, best, cur), flush=True)


def f1(pred, gt):
    import official_metric as M
    acc = np.zeros(4)
    for i in gt:
        P_ = [M.to_poly(p) for p in pred[i] if p is not None]
        G = [M.to_poly(g) for g in gt[i]]
        r, s = M.tiou_image(P_, G); acc += [r, s, len(G), len(P_)]
    R, Q = acc[0] / acc[2], acc[1] / acc[3]
    return 2 * R * Q / (R + Q)


def edges(items):
    from edge_bias import collect, DIRS
    D = collect(items)
    return {k: float(np.median(D[k])) if len(D[k]) else float("nan") for k in DIRS}, min(len(D[k]) for k in DIRS)


def fmt(e):
    return "L %+.2f R %+.2f T %+.2f B %+.2f" % (e["L"], e["R"], e["T"], e["B"])


def run_sim():
    import csv
    from simulate_color_mask_shift import palette_lut, encode, jpeg_quality
    from geom_fg_refine_val import poly_v2, THR, load_gt
    test = sorted(glob.glob(os.path.join(ROOT, "9_30_test_set", "test", "IR", "image", "*.jpg")))
    color_files = [f for f in test if is_color(imread(f))]
    qc = int(np.median([jpeg_quality(f) for f in color_files[:40]]))
    lut, (lo, hi) = palette_lut(color_files)
    ids = open(os.path.join(HERE, "val_ids.txt")).read().split()
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    sim, polys = {}, {}
    for i in ids:
        g = imread(os.path.join(ROOT, "9_16_train_set", "train", "IR", "image", i + ".jpg"))[..., 0].astype(np.float32)
        M_ = g > 20
        a, b = np.percentile(g[M_], [1, 99.5]) if M_.sum() > 100 else (0, 255)
        col = lut[np.clip((g - a) / (b - a + 1e-6) * (hi - lo) + lo, 0, 255).astype(np.uint8)]
        col[~M_] = 0
        sim[i] = encode(col, qc, 2)
        polys[i] = [p for p in (poly_v2(o["xy"], "IR") for o in raw[("IR", i)] if o["conf"] >= THR[o["label"]]) if p]
    gt = {i: load_gt("IR", i) for i in ids}
    sets = {"G02": [i for i in ids if grp.get(i) == "G02"], "近拍": [i for i in ids if grp.get(i) != "G02"], "全部": ids}
    print("JPEG 品質 %d；%s" % (qc, {k: len(v) for k, v in sets.items()}))
    t, _ = edges((sim[i], gt[i]) for i in sets["G02"]); print("模擬彩色 GT（目標，G02 小面板）：", fmt(t))
    runs = [("不裁", None, None), ("舊遮罩", .5, False)] + [("修正遮罩", p, True) for p in (1.0, .75, .5, .25, 0, -.25, -.5, -.75, -1.0)]
    for name, pad, fixed in runs:
        pred = polys if pad is None else {i: trim(sim[i], polys[i], pad, fixed) for i in ids}
        row = ["%s %.4f" % (k, f1({i: pred[i] for i in v}, {i: gt[i] for i in v})) for k, v in sets.items()]
        e, n = edges((sim[i], [p for p in pred[i] if p is not None]) for i in sets["G02"])
        print("%-5s 留邊 %-5s %s ｜G02 四邊 %s" % (name, "" if pad is None else pad, "  ".join(row), fmt(e)), flush=True)


def color_keys(S):
    out = []
    for k in sorted(S):
        if "/IR/" in k and S[k] and is_color(imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))):
            out.append(k)
    return out


def match_base(obj_polys, base_polys):
    """現況物件 → 基礎檔（裁切前）同一片面板：最大重疊（現況 = 基礎檔裁切 / 之後少量清理的結果）。"""
    B = [poly(p) for p in base_polys]
    C = np.array([[b.centroid.x, b.centroid.y] for b in B])
    out = []
    for p in obj_polys:
        q = poly(p); o = np.argsort(np.linalg.norm(C - [q.centroid.x, q.centroid.y], axis=1))[:6]
        best, bi = 0.0, -1
        for j in o:
            i = q.intersection(B[j]).area / max(q.union(B[j]).area, 1e-6)
            if i > best:
                best, bi = i, int(j)
        out.append(bi if best >= .7 else -1)
    return out


def new_polys(S, k, base, pad):
    img = imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
    B = [o["points"] for o in base[k]]
    ref = trim(img, B, pad, True)
    m = match_base([o["points"] for o in S[k]], B)
    res = []
    for o, j in zip(S[k], m):
        r = ref[j] if j >= 0 else None
        res.append(r if r is not None and len(r) >= 3 and poly(r).area > 0 else None)
    return img, res


def run_real():
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_regrid_all.json"), encoding="utf-8"))
    base = json.load(open(BASE, encoding="utf-8"))
    keys = color_keys(S)
    e, _ = edges((imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))), [o["points"] for o in S[k]]) for k in keys)
    print("彩色現況（舊遮罩留邊 0.5）：", fmt(e))
    for pad in (.5, .25, 0, -.25, -.5, -.75):
        items, ar, unmatched = [], [], 0
        for k in keys:
            img, res = new_polys(S, k, base, pad)
            items.append((img, [r for r in res if r is not None]))
            for o, r in zip(S[k], res):
                if r is None:
                    unmatched += 1
                else:
                    ar.append(poly(r).area / poly(o["points"]).area)
        e, _ = edges(items)
        print("修正遮罩 留邊 %-5s %s ｜面積比中位 %.4f、平均 %.4f；對不上 %d" % (pad, fmt(e), np.median(ar), np.mean(ar), unmatched), flush=True)


def run_vecbuild(d, base_name, out):
    """現況彩色框 ∩ 修正後前景往內縮 d：只動貼黑背景的外側邊。"""
    S = json.load(open(os.path.join(ROOT, base_name), encoding="utf-8"))
    keys = color_keys(S); st = collections.Counter(); ar = []; items = []
    for k in keys:
        img = imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        res = vector_trim(img, [o["points"] for o in S[k]], d)
        new = []
        for o, r in zip(S[k], res):
            a0 = poly(o["points"]).area
            if r is None or len(r) < 3 or poly(r).area < .6 * a0:
                st["kept"] += 1; new.append(o); continue
            a = poly(r).area / a0
            if a > .9995:
                st["same"] += 1; new.append(o)
            else:
                st["trimmed"] += 1; new.append(dict(o, points=r))
            ar.append(a)
        S[k] = new; items.append((img, [o["points"] for o in new]))
    e, _ = edges(items)
    p = os.path.join(ROOT, out)
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("內縮 %.2f：%s；面積比平均 %.4f；四邊 %s → %s（SHA-256 %s）" % (d, dict(st), np.mean(ar), fmt(e), out, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))


def run_build(pad, base_name, out):
    S = json.load(open(os.path.join(ROOT, base_name), encoding="utf-8"))
    base = json.load(open(BASE, encoding="utf-8"))
    keys = color_keys(S); st = collections.Counter(); ar = []
    for k in keys:
        _, res = new_polys(S, k, base, pad)
        new = []
        for o, r in zip(S[k], res):
            if r is None:
                st["kept"] += 1; new.append(o)
            else:
                st["changed" if r != o["points"] else "same"] += 1
                ar.append(poly(r).area / poly(o["points"]).area)
                new.append(dict(o, points=r))
        S[k] = new
    p = os.path.join(ROOT, out)
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("彩色 %d 張：%s；面積比中位 %.4f → %s（SHA-256 %s）" % (len(keys), dict(st), np.median(ar), out, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "sim":
        run_sim()
    elif sys.argv[1] == "vec":
        run_vec()
    elif sys.argv[1] == "vecbuild":
        run_vecbuild(float(o["d"]), o.get("base", "FINAL_submission_regrid_all.json"), o["out"])
    elif sys.argv[1] == "real":
        run_real()
    else:
        run_build(float(o["pad"]), o.get("base", "FINAL_submission_regrid_all.json"), o.get("out", "submission_TC_colfix.json"))
