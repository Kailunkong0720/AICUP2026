# -*- coding: utf-8 -*-
"""外框四邊的系統性偏差（11/5）：彩色 IR 沒有四角點模型修正，偵測管線的偏差可能還在，而面板只有 36×60 px、對 0.5 px 很敏感。
  mask  各類外框的四邊相對前景遮罩邊界的位置（只用外側是黑背景的邊）：訓練 GT、留出圖管線輸出、測試灰階（修正後）、測試彩色
        GT 和遮罩的關係是目標；彩色外框和目標的差 = 該往哪個方向調
  sweep 留出圖管線輸出（沒經四角點模型，等同彩色的狀態）：全域調整四邊 (L, R, T, B) 的官方 TIoU，看偏差修掉能賺多少
用法：python edge_bias.py mask | sweep
"""
import json, os, sys, glob, pickle, collections
import numpy as np
import cv2
from offset_probe import edges_vs_fg, imread, TRAIN, ROOT, HERE

DIRS = "LRTB"


def axis_quad(pts):
    q = np.asarray(pts, np.float64)
    if len(q) != 4:
        r = cv2.minAreaRect(q.astype(np.float32)); q = cv2.boxPoints(r).astype(np.float64)
    return q


def stats(D, name):
    if not all(len(D[k]) for k in DIRS):
        print("%-22s 樣本不足 %s" % (name, {k: len(D[k]) for k in DIRS}))
        return
    m = {k: float(np.median(D[k])) for k in DIRS}
    print("%-22s L %+.3f R %+.3f T %+.3f B %+.3f ｜n %s" % (name, m["L"], m["R"], m["T"], m["B"], "/".join(str(len(D[k])) for k in DIRS)))
    return m


def collect(items):
    """items: iterable of (img, [points...])"""
    D = collections.defaultdict(list)
    for img, polys in items:
        for p in polys:
            q = axis_quad(p)
            (_, _), (_, _), a = cv2.minAreaRect(q.astype(np.float32))
            if min(abs(a), abs(a - 90), abs(a + 90)) > 3:
                continue
            e = edges_vs_fg(img, q)
            if e:
                for k, v in e.items():
                    D[k].append(v)
    return D


def run_mask():
    from build_fg_refined_submission import is_color, short_side
    from geom_fg_refine_val import poly_v2, THR, load_gt
    from ovfix_val import fg
    from artifact_fix import artifacts
    from merge_fix import merge_image
    from overlap_fix import fix_image
    fs = sorted(glob.glob(os.path.join(TRAIN, "IR", "label", "*.json")))

    def gt_items(cond):
        for f in fs[::2]:
            i = os.path.basename(f)[:-5]; sh = json.load(open(f, encoding="utf-8"))["shapes"]
            P = [s["points"] for s in sh if len(s["points"]) == 4]
            if P and cond(P):
                yield imread(os.path.join(TRAIN, "IR", "image", i + ".jpg")), P
    short = lambda P: float(np.median([min(cv2.minAreaRect(np.asarray(p, np.float32))[1]) for p in P]))
    T = {}
    T["dense"] = stats(collect(gt_items(lambda P: short(P) < 45)), "訓練 GT（小面板）")
    T["close"] = stats(collect(gt_items(lambda P: short(P) >= 45)), "訓練 GT（近拍）")
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))

    def val_items(kind):
        for (m, i), objs in sorted(raw.items()):
            if m != "IR":
                continue
            o0 = [{"label": o["label"], "points": poly_v2(o["xy"], "IR")} for o in objs if o["conf"] >= THR[o["label"]]]
            o0 = [o for o in o0 if o["points"]]
            if not o0 or (short_side(o0) < 40) != (kind == "dense"):
                continue
            img = imread(os.path.join(TRAIN, "IR", "image", i + ".jpg"))
            f = fg(img, o0, "IR")
            yield img, [o["points"] for o in f]
    stats(collect(val_items("dense")), "留出管線（密集）")
    stats(collect(val_items("close")), "留出管線（近拍）")
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_regrid_all.json"), encoding="utf-8"))
    A = json.load(open(os.path.join(ROOT, "FINAL_submission_ovfix.json"), encoding="utf-8"))

    def test_items(kind, src):
        for k in sorted(src):
            if "/IR/" not in k or not src[k]:
                continue
            img = imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
            c = is_color(img)
            kd = "color" if c else ("dense" if short_side(src[k]) < 40 else "close")
            if kd == kind:
                yield img, [o["points"] for o in src[k]]
    stats(collect(test_items("dense", A)), "測試 密集（修正前）")
    stats(collect(test_items("dense", S)), "測試 密集（修正後）")
    stats(collect(test_items("close", A)), "測試 近拍（修正前）")
    stats(collect(test_items("close", S)), "測試 近拍（修正後）")
    stats(collect(test_items("color", S)), "測試 彩色（現況）")


def shift_edges(pts, dL, dR, dT, dB):
    """多邊形轉成軸向框的四邊調整：點依相對中心的位置線性內插位移，矩形會得到精確的四邊位移，轉角 / 多點都適用。"""
    p = np.asarray(pts, np.float64)
    x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
    tx = (p[:, 0] - x0) / max(x1 - x0, 1e-6); ty = (p[:, 1] - y0) / max(y1 - y0, 1e-6)
    q = p.copy()
    q[:, 0] += (1 - tx) * dL + tx * dR
    q[:, 1] += (1 - ty) * dT + ty * dB
    return q.tolist()


def run_sweep():
    from geom_fg_refine_val import poly_v2, THR, load_gt
    from build_fg_refined_submission import short_side
    from ovfix_val import fg
    from artifact_fix import artifacts
    from merge_fix import merge_image
    from overlap_fix import fix_image
    import official_metric as M
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    state = collections.defaultdict(list)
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
        state["dense" if short_side(o0) < 40 else "close"].append(([o["points"] for o in f], [M.to_poly(x) for x in load_gt("IR", i)]))

    def F(kind, e):
        acc = np.zeros(4)
        for polys, G in state[kind]:
            P_ = [M.to_poly(shift_edges(p, *e)) for p in polys]
            r, s = M.tiou_image(P_, G); acc += [r, s, len(G), len(P_)]
        return 2 * (acc[0] / acc[2]) * (acc[1] / acc[3]) / (acc[0] / acc[2] + acc[1] / acc[3])
    for kind in ("dense", "close"):
        print("%s %d 張：基準 %.4f" % (kind, len(state[kind]), F(kind, (0, 0, 0, 0))))
        best = (0, 0, 0, 0); cur = F(kind, best)
        for rounds in range(3):                        # 座標下降：四邊輪流找最佳
            for dim in range(4):
                vals = []
                for v in (-1.5, -1.25, -1, -.75, -.5, -.25, 0, .25, .5, .75, 1):
                    e = list(best); e[dim] = v; vals.append((F(kind, e), v))
                f, v = max(vals)
                if f > cur + 1e-5:
                    cur = f; b = list(best); b[dim] = v; best = tuple(b)
            print("  第 %d 輪 (L,R,T,B) = %s → %.4f" % (rounds + 1, best, cur), flush=True)


if __name__ == "__main__":
    {"mask": run_mask, "sweep": run_sweep}[sys.argv[1]]()
