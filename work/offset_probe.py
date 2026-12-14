# -*- coding: utf-8 -*-
"""外框是否有系統性的半像素偏移（11/5）。
前景遮罩的輪廓座標是像素中心；標註工具的座標可能以像素左上角為原點，兩者差 (+0.5, +0.5)。面板只有 36×60 px 時，0.5 px 偏移約損失 4～5% IoU。
三個量測：
  gt   訓練集：GT 外框四邊，相對前景遮罩邊界（主辦單位依標註塗黑）的有號距離；左右、上下不對稱 = 座標偏移
  pipe 留出圖：正式流程未修正外框 vs GT 的平均偏移（中心差、寬高差），再試全域平移 dx, dy 對官方 TIoU 的影響
  ref  測試集：四角點模型對灰階 / EO 外框平均移動多少（模型是對著 GT 訓練的，平均移動 = 偵測管線的系統偏差）
用法：python offset_probe.py gt | pipe | ref
"""
import json, os, sys, glob, pickle, collections
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
TRAIN = os.path.join(ROOT, "9_16_train_set", "train")


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def edges_vs_fg(img, poly, thr=20):
    """把多邊形的最小外接矩形轉正，沿四邊法線找前景邊界：回傳 (左, 右, 上, 下) 的「框邊 − 遮罩邊界」（+ = 框往影像右 / 下）。
    遮罩邊界 = 灰階跨過門檻的次像素位置，用像素中心 = 整數座標。只用外側是黑色背景的邊。"""
    p = np.asarray(poly, np.float64)
    x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
    H, W = img.shape[:2]
    if x0 < 8 or y0 < 8 or x1 > W - 9 or y1 > H - 9 or len(p) != 4:
        return None
    g = img.max(2).astype(np.float32)
    res = [None] * 4

    def cross(line, inward):
        # line 由外往內取樣；找第一次 > thr 的次像素位置
        v = line if inward > 0 else line[::-1]
        k = np.where(v > thr)[0]
        if len(k) == 0 or k[0] == 0:
            return None
        k = k[0]
        return (k - 1) + (thr - v[k - 1]) / (v[k] - v[k - 1] + 1e-6)
    ym0, ym1 = int(y0 + .3 * (y1 - y0)), int(y0 + .7 * (y1 - y0))
    xm0, xm1 = int(x0 + .3 * (x1 - x0)), int(x0 + .7 * (x1 - x0))
    if ym1 <= ym0 or xm1 <= xm0:
        return None
    L, R, T, B = [], [], [], []
    for y in range(ym0, ym1 + 1):
        s = int(x0) - 7
        c = cross(g[y, s:s + 14], 1)
        if c is not None:
            L.append(s + c)
        s = int(x1) - 6
        c = cross(g[y, s:s + 14], -1)
        if c is not None:
            R.append(s + 13 - c)
    for x in range(xm0, xm1 + 1):
        s = int(y0) - 7
        c = cross(g[s:s + 14, x], 1)
        if c is not None:
            T.append(s + c)
        s = int(y1) - 6
        c = cross(g[s:s + 14, x], -1)
        if c is not None:
            B.append(s + 13 - c)

    def edge_at(i, axis, lo, hi):
        # 多邊形邊在該範圍的平均座標：左右邊用 x、上下邊用 y
        return None
    quad = p[np.argsort(np.arctan2(p[:, 1] - p[:, 1].mean(), p[:, 0] - p[:, 0].mean()))]
    quad = np.roll(quad, -int(np.argmin(quad.sum(1))), 0)            # TL, TR, BR, BL
    tl, tr, br, bl = quad
    # 外側要是黑色背景（只有 3 成以上的掃描線抓到邊界才算）
    out = {}
    if len(L) > .6 * (ym1 - ym0 + 1):
        out["L"] = (tl[0] + bl[0]) / 2 - float(np.median(L))
    if len(R) > .6 * (ym1 - ym0 + 1):
        out["R"] = (tr[0] + br[0]) / 2 - float(np.median(R))
    if len(T) > .6 * (xm1 - xm0 + 1):
        out["T"] = (tl[1] + tr[1]) / 2 - float(np.median(T))
    if len(B) > .6 * (xm1 - xm0 + 1):
        out["B"] = (bl[1] + br[1]) / 2 - float(np.median(B))
    return out


def run_gt():
    for mod in ("IR", "EO"):
        fs = sorted(glob.glob(os.path.join(TRAIN, mod, "label", "*.json")))
        D = collections.defaultdict(list)
        for f in fs[::2 if mod == "IR" else 4]:
            i = os.path.basename(f)[:-5]
            img = imread(os.path.join(TRAIN, mod, "image", i + ".jpg"))
            for s in json.load(open(f, encoding="utf-8"))["shapes"]:
                if len(s["points"]) != 4:
                    continue
                pts = np.asarray(s["points"], float)
                (_, _), (w, h), a = cv2.minAreaRect(pts.astype(np.float32))
                if min(abs(a), abs(a - 90), abs(a + 90)) > 3:      # 只用接近軸向的框，四邊方向才明確
                    continue
                e = edges_vs_fg(img, pts)
                if e:
                    for k, v in e.items():
                        D[k].append(v)
        print("%s GT 邊 − 遮罩邊界（像素中心 = 整數；+ = GT 邊在遮罩邊界右 / 下）" % mod)
        for k in "LRTB":
            v = np.array(D[k])
            if len(v):
                print("   %s n=%6d 中位 %+.3f 平均 %+.3f IQR %.3f" % (k, len(v), np.median(v), v.mean(), np.subtract(*np.percentile(v, [75, 25]))))
        if all(len(D[k]) for k in "LRTB"):
            print("   → 水平偏移 (L+R)/2 %+.3f；外擴 (R−L)/2 %+.3f；垂直偏移 (T+B)/2 %+.3f；外擴 (B−T)/2 %+.3f" % (
                (np.median(D["L"]) + np.median(D["R"])) / 2, (np.median(D["R"]) - np.median(D["L"])) / 2, (np.median(D["T"]) + np.median(D["B"])) / 2, (np.median(D["B"]) - np.median(D["T"])) / 2))


def run_pipe():
    from geom_fg_refine_val import poly_v2, THR, load_gt
    from build_fg_refined_submission import short_side
    from ovfix_val import fg
    from artifact_fix import artifacts
    from merge_fix import merge_image
    from overlap_fix import fix_image
    import official_metric as M
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    img_cache = {}
    rows = collections.defaultdict(list)
    state = []
    for (m, i), objs in sorted(raw.items()):
        if m != "IR":
            continue
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], "IR")} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        if not o0:
            continue
        img = imread(os.path.join(TRAIN, "IR", "image", i + ".jpg"))
        f = fg(img, o0, "IR"); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
        f, _ = merge_image(f, 640, 512); f, _ = fix_image(f)
        kind = "dense" if short_side(o0) < 40 else "close"
        G = load_gt("IR", i)
        state.append((kind, f, G))
        GP = [M.to_poly(x) for x in G]; GC = np.array([[g.centroid.x, g.centroid.y] for g in GP]) if GP else np.zeros((0, 2))
        for o in f:
            q = M.to_poly(o["points"])
            if q.area <= 0 or not len(GC):
                continue
            j = int(np.argmin(np.linalg.norm(GC - [q.centroid.x, q.centroid.y], axis=1)))
            g = GP[j]; i_ = q.intersection(g).area; iou = i_ / (q.area + g.area - i_ + 1e-9)
            if iou < .6:
                continue
            bq, bg = q.bounds, g.bounds
            rows[kind].append((g.centroid.x - q.centroid.x, g.centroid.y - q.centroid.y, (bg[2] - bg[0]) - (bq[2] - bq[0]), (bg[3] - bg[1]) - (bq[3] - bq[1]), iou, g.area / q.area))
    for kind, v in rows.items():
        a = np.array(v)
        print("%-6s %6d 片：GT − 預測 中心 dx %+.3f dy %+.3f（中位 %+.3f %+.3f）；寬差 %+.3f 高差 %+.3f；IoU 平均 %.4f；面積比 %.4f" % (
            kind, len(a), a[:, 0].mean(), a[:, 1].mean(), np.median(a[:, 0]), np.median(a[:, 1]), np.median(a[:, 2]), np.median(a[:, 3]), a[:, 4].mean(), np.median(a[:, 5])))

    def f1(kind, dx, dy):
        acc = np.zeros(4)
        for kd, f, G in state:
            if kd != kind:
                continue
            P_ = [M.to_poly([[x + dx, y + dy] for x, y in o["points"]]) for o in f]
            GP = [M.to_poly(x) for x in G]
            r, s = M.tiou_image(P_, GP); acc += [r, s, len(GP), len(P_)]
        return 2 * (acc[0] / acc[2]) * (acc[1] / acc[3]) / (acc[0] / acc[2] + acc[1] / acc[3])
    for kind in ("dense", "close"):
        print(kind, "全域平移 TIoU：", "  ".join("(%+.2f,%+.2f) %.4f" % (dx, dy, f1(kind, dx, dy)) for dx, dy in ((0, 0), (.25, .25), (.5, .5), (.75, .75), (-.25, -.25), (.5, 0), (0, .5))))


def run_ref():
    from build_fg_refined_submission import is_color, short_side
    A = json.load(open(os.path.join(ROOT, "FINAL_submission_ovfix.json"), encoding="utf-8"))
    B = json.load(open(os.path.join(ROOT, "FINAL_submission_quadENS3.json"), encoding="utf-8"))
    rows = collections.defaultdict(list)
    for k in sorted(A):
        if not A[k] or len(A[k]) != len(B[k]):
            continue
        if "/EO/" in k:
            kind = "EO"
        else:
            img = imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
            kind = "color" if is_color(img) else ("dense" if short_side(A[k]) < 40 else "close")
        for a, b in zip(A[k], B[k]):
            pa, pb = np.asarray(a["points"], float), np.asarray(b["points"], float)
            from shapely.geometry import Polygon
            qa, qb = Polygon(pa), Polygon(pb)
            if not qa.is_valid or not qb.is_valid or qa.area <= 0:
                continue
            rows[kind].append((qb.centroid.x - qa.centroid.x, qb.centroid.y - qa.centroid.y, qb.area / qa.area, np.sqrt(qa.area)))
    for kind, v in rows.items():
        a = np.array(v)
        print("%-6s %6d 片：修正後 − 修正前 中心 dx %+.3f dy %+.3f（中位 %+.3f %+.3f）；面積比中位 %.4f；√面積中位 %.1f" % (kind, len(a), a[:, 0].mean(), a[:, 1].mean(), np.median(a[:, 0]), np.median(a[:, 1]), np.median(a[:, 2]), np.median(a[:, 3])))


def run_refined():
    """四角點模型訓練時隨機翻轉，學不到有方向的偏移。留出圖真實 GT：修正後外框是否還有全域偏移，全域平移能不能提分（EO、灰階）。"""
    import quad_refine as Q
    import official_metric as M
    from geom_fg_refine_val import poly_v2, THR, load_gt
    from build_fg_refined_submission import short_side
    from artifact_fix import artifacts
    from merge_fix import merge_image
    from overlap_fix import fix_image
    from ovfix_val import fg
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    grid = [(0, 0)] + [(d, d) for d in (-.5, -.3, -.15, .15, .3, .5)] + [(d, 0) for d in (-.3, -.15, .15, .3)] + [(0, d) for d in (-.3, -.15, .15, .3)]
    for mod, spec, (W, H) in (("EO", ",_s192,_s256", (1920, 1080)), ("IR", ",_s192", (640, 512))):
        nets = Q.load_groups(mod, spec)
        state = collections.defaultdict(list); off = collections.defaultdict(list)
        for (m, i), objs in sorted(raw.items()):
            if m != mod:
                continue
            o0 = [{"label": o["label"], "points": poly_v2(o["xy"], mod)} for o in objs if o["conf"] >= THR[o["label"]]]
            o0 = [o for o in o0 if o["points"]]
            if not o0:
                continue
            img = Q.imread(os.path.join(Q.TRAIN, mod, "image", i + ".jpg"))
            f = fg(img, o0, mod); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
            f, _ = merge_image(f, W, H); f, _ = fix_image(f)
            ref = Q.refine_groups(nets, img, [np.asarray(o["points"], float) for o in f])
            G = [M.to_poly(x) for x in load_gt(mod, i)]
            kind = "EO" if mod == "EO" else ("dense" if short_side(o0) < 40 else "close")
            state[kind].append((ref, G))
            GC = np.array([[g.centroid.x, g.centroid.y] for g in G]) if G else np.zeros((0, 2))
            for r in ref:
                q = M.to_poly(r.tolist())
                if q.area <= 0 or not len(GC):
                    continue
                j = int(np.argmin(np.linalg.norm(GC - [q.centroid.x, q.centroid.y], axis=1)))
                g = G[j]; x = q.intersection(g).area
                if x / (q.area + g.area - x + 1e-9) >= .7:
                    off[kind].append((g.centroid.x - q.centroid.x, g.centroid.y - q.centroid.y, g.area / q.area))

        def F(kind, dx, dy):
            acc = np.zeros(4)
            for ref, G in state[kind]:
                P_ = [M.to_poly((r + [dx, dy]).tolist()) for r in ref]
                x, s = M.tiou_image(P_, G); acc += [x, s, len(G), len(P_)]
            return 2 * (acc[0] / acc[2]) * (acc[1] / acc[3]) / (acc[0] / acc[2] + acc[1] / acc[3])
        for kind in state:
            a = np.array(off[kind])
            print("%-6s %d 張 %d 片：GT − 修正後 中心 dx %+.3f dy %+.3f（平均 %+.3f %+.3f）；面積比 %.4f" % (kind, len(state[kind]), len(a), np.median(a[:, 0]), np.median(a[:, 1]), a[:, 0].mean(), a[:, 1].mean(), np.median(a[:, 2])))
            print("   全域平移 TIoU：" + "  ".join("(%+.2f,%+.2f) %.4f" % (dx, dy, F(kind, dx, dy)) for dx, dy in grid), flush=True)


if __name__ == "__main__":
    {"gt": run_gt, "pipe": run_pipe, "ref": run_ref, "refined": run_refined}[sys.argv[1]]()
