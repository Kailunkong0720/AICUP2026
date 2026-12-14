# -*- coding: utf-8 -*-
"""黑縫邊界直接解析（11/5）。塗黑範圍來自標註外框，所以貼著黑縫的邊，位置可以從影像算出來，不必靠模型預測。
做法：沿四邊法線掃描 RGB 最大值，找亮 → 黑的次像素交叉點，直線擬合後加上「標註邊 − 交叉點」的固定關係 rel；≥ 70% 掃描線找得到黑縫才採用，和原邊差 > max_move 不動。
沒有黑縫的邊維持原樣（面板之間只有灰線時）。
用法：
  python edge_snap.py val           留出圖真實 GT（灰階）：四角點模型輸出 → 解析黑縫，官方 TIoU
  python edge_snap.py simval        模擬彩色留出圖
  python edge_snap.py rel           測試彩色：量最終檔相對交叉點的關係與離散度
  python edge_snap.py build base=FINAL_submission_colqR.json out=submission_TC_colqB.json [max_move=1]
"""
import collections, hashlib, json, os, pickle, sys
import numpy as np
import cv2
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
SIDE = "LRTB"
REL_GRAY_DENSE = (.893, -.846, .879, -.832)
REL_GRAY_CLOSE = (1.012, -.396, .736, -.014)


def order(q):
    q = np.asarray(q, np.float64)
    if len(q) != 4:
        q = cv2.boxPoints(cv2.minAreaRect(q.astype(np.float32))).astype(np.float64)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), 0)           # TL, TR, BR, BL


def sample(mc, pts):
    return cv2.remap(mc, pts[:, 0].astype(np.float32).reshape(-1, 1), pts[:, 1].astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).ravel()


def crossings(mc, a, b, outward, thr=20, n=15, reach=3.0):
    """邊 a→b；回傳 [(t, d)]：d = 交叉點相對原邊沿 outward 的有號距離。從邊內 2 px 往外掃，要先亮後黑。"""
    ds = np.arange(-2.5, reach + .01, .25)
    res = []
    for t in np.linspace(.12, .88, n):
        base = a + t * (b - a)
        v = sample(mc, base + ds[:, None] * outward)
        bright = np.where(v > thr * 3)[0]
        if len(bright) == 0:
            continue
        k0 = bright[0]
        below = np.where(v[k0:] < thr)[0]
        if len(below) == 0:
            continue
        k = k0 + below[0]
        d = ds[k - 1] + (v[k - 1] - thr) / max(v[k - 1] - v[k], 1e-6) * .25
        res.append((t, float(d)))
    return res


def edge_lines(mc, Q):
    """四邊：L, R, T, B → (a, b, u_out)。"""
    TL, TR, BR, BL = Q
    u = (TR + BR - TL - BL); u /= np.linalg.norm(u) + 1e-9
    v = (BL + BR - TL - TR); v /= np.linalg.norm(v) + 1e-9
    return {"L": (TL, BL, -u), "R": (TR, BR, u), "T": (TL, TR, -v), "B": (BL, BR, v)}, u, v


def measure(mc, q, frac=.7):
    """每邊相對交叉點的位置（+ = 沿影像右 / 下方向，和 edge_bias 同定義）；沒有黑縫的邊 None。"""
    Q = order(q)
    E, u, v = edge_lines(mc, Q)
    out = {}
    for s, (a, b, n) in E.items():
        c = crossings(mc, a, b, n)
        if len(c) < frac * 15:
            out[s] = None; continue
        d = np.array([x[1] for x in c])
        sign = -1 if s in "LT" else 1        # 交叉點在邊外 d → 邊相對交叉點（往右 / 下為正）
        out[s] = sign * -np.median(d) * (1 if s in "RB" else 1)
    return out, Q


def snap(mc, polys, rel, max_move=1.0, frac=.7, sides=SIDE):
    """回傳新點列表（每片 4 點或原樣）與統計。rel = 標註邊相對交叉點的位置 (L, R, T, B)，正 = 右 / 下。sides：只解析這幾邊。"""
    out, st = [], collections.Counter()
    R = dict(zip(SIDE, rel))
    for q in polys:
        if len(q) < 3:
            out.append(q); continue
        Q = order(q)
        E, u, v = edge_lines(mc, Q)
        lines, moved = {}, False
        for s, (a, b, n) in E.items():
            lines[s] = (a, b)
            if s not in sides:
                continue
            c = crossings(mc, a, b, n)
            ax = u if s in "LR" else v
            if len(c) < frac * 15:
                st["no_gap"] += 1; continue
            t = np.array([x[0] for x in c]); d = np.array([x[1] for x in c])
            # 交叉點 = 邊上 t 處 + d × 法線；d 對 t 線性擬合（去離群），得到黑縫邊的直線
            k = np.ones(len(t), bool)
            for _ in range(2):
                m, b0 = np.polyfit(t[k], d[k], 1)
                r = d - (m * t + b0)
                k2 = np.abs(r) <= max(2.5 * 1.4826 * np.median(np.abs(r[k])), .25)
                if k2.sum() < 5:
                    break
                k = k2
            # 目標邊：交叉點 + rel（沿 ax）。換成沿法線的位移量：邊要沿 n 移動 dn
            sgn = 1.0 if s in "RB" else -1.0       # n = sgn × ax
            d0, d1 = b0, m + b0                    # 邊兩端的交叉點距離（沿 n）
            n0, n1 = d0 + sgn * R[s], d1 + sgn * R[s]
            if max(abs(n0), abs(n1)) > max_move:
                st["too_far"] += 1; continue
            lines[s] = (a + n0 * n, b + n1 * n); moved = True; st["snapped"] += 1
        if not moved:
            out.append(q); continue

        def inter(p, q_):
            a1, b1 = p; a2, b2 = q_
            A = np.array([b1 - a1, a2 - b2]).T
            if abs(np.linalg.det(A)) < 1e-6:
                return None
            return a1 + np.linalg.solve(A, a2 - a1)[0] * (b1 - a1)
        pts = [inter(lines["T"], lines["L"]), inter(lines["T"], lines["R"]), inter(lines["B"], lines["R"]), inter(lines["B"], lines["L"])]
        if any(p is None for p in pts) or np.abs(np.array(pts) - Q).max() > 2.5 * max_move:
            st["bad_corner"] += 1; out.append(q); continue
        out.append([[float(x), float(y)] for x, y in pts])
    return out, st


def f1(a):
    return 2 * (a[0] / a[2]) * (a[1] / a[3]) / (a[0] / a[2] + a[1] / a[3])


def run_val():
    import quad_refine as Q
    import official_metric as M
    from geom_fg_refine_val import poly_v2, THR, load_gt
    from build_fg_refined_submission import short_side
    from artifact_fix import artifacts
    from merge_fix import merge_image
    from overlap_fix import fix_image
    from ovfix_val import fg
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    grp = Q.load_groups("IR", ",_s192")
    acc = collections.defaultdict(lambda: np.zeros(4)); tot = collections.Counter()
    for (m, i), objs in sorted(raw.items()):
        if m != "IR":
            continue
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], "IR")} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        if not o0:
            continue
        img = Q.imread(os.path.join(Q.TRAIN, "IR", "image", i + ".jpg")); mc = img.max(2).astype(np.float32)
        f = fg(img, o0, "IR"); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
        f, _ = merge_image(f, 640, 512); f, _ = fix_image(f)
        ref = [r.tolist() for r in Q.refine_groups(grp, img, [np.asarray(o["points"], float) for o in f])]
        G = [M.to_poly(x) for x in load_gt("IR", i)]
        kind = "dense" if short_side(o0) < 40 else "close"
        rel = REL_GRAY_DENSE if kind == "dense" else REL_GRAY_CLOSE
        v = {"模型": ref}
        for sd in ("L", "T", "R", "B", "LT"):
            v["只解析 " + sd], st = snap(mc, ref, rel, .5, sides=sd)
            tot.update(st)
        for nm, pl in v.items():
            r, s = M.tiou_image([M.to_poly(p) for p in pl], G)
            acc[(kind, nm)] += [r, s, len(G), len(pl)]; acc[("全部", nm)] += [r, s, len(G), len(pl)]
    print("統計：", dict(tot))
    names = ["模型"] + ["只解析 " + s for s in ("L", "T", "R", "B", "LT")]
    for kind in ("全部", "dense", "close"):
        print("%-6s %s" % (kind, "  ".join("%s %.4f" % (nm, f1(acc[(kind, nm)])) for nm in names)))


def run_simval():
    import color_refine as CR
    import quad_refine as Q
    import official_metric as M
    from color_fgfix import trim
    from geom_fg_refine_val import poly_v2, THR, load_gt
    from edge_bias import collect
    lut, lo, hi, q = CR.get_lut()
    ids = sorted(open(os.path.join(HERE, "val_ids.txt")).read().split())
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb")); g = Q.groups()
    nets = [[CR.load_col(t)] for t in ("", "_s192")]
    acc = collections.defaultdict(lambda: np.zeros(4))
    rel = (1.31, -1.17, 1.20, -1.11)
    for i in ids:
        polys = [p for p in (poly_v2(o["xy"], "IR") for o in raw.get(("IR", i), []) if o["conf"] >= THR[o["label"]]) if p]
        if not polys:
            continue
        img = Q.imread(os.path.join(Q.TRAIN, "IR", "image", i + ".jpg")); G = [M.to_poly(x) for x in load_gt("IR", i)]
        sim = CR.sim_color(img, CR.gt_polys("IR", i), lut, lo, hi, q); mc = sim.max(2).astype(np.float32)
        base = [p for p in trim(sim, polys, .5, False) if p is not None]
        ref = [r.tolist() for r in Q.refine_groups(nets, CR.maxchan(sim), [np.asarray(p, float) for p in base])]
        kind = "G02" if g.get(i) == "G02" else "其他"
        for nm, pl in (("模型", ref), ("解析 ±1.0", snap(mc, ref, rel, 1.0)[0])):
            r, s = M.tiou_image([M.to_poly(p) for p in pl], G)
            acc[(kind, nm)] += [r, s, len(G), len(pl)]; acc[("全部", nm)] += [r, s, len(G), len(pl)]
    for kind in ("全部", "G02", "其他"):
        print("%-5s %s" % (kind, "  ".join("%s %.4f" % (nm, f1(acc[(kind, nm)])) for nm in ("模型", "解析 ±1.0"))))


def color_rel(S, keys, imread):
    """最終檔彩色外框相對交叉點的中位關係（排行榜驗證過的全域位置）與離散度。"""
    D = collections.defaultdict(list)
    for k in keys:
        mc = imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))).max(2).astype(np.float32)
        for o in S[k]:
            Q_ = order(o["points"])
            E, _, _ = edge_lines(mc, Q_)
            for s, (a, b, n) in E.items():
                c = crossings(mc, a, b, n)
                if len(c) >= .7 * 15:
                    D[s].append(-(1.0 if s in "RB" else -1.0) * float(np.median([x[1] for x in c])))
    rel = tuple(float(np.median(D[s])) for s in SIDE)
    print("彩色外框相對黑縫交叉點（+ = 右 / 下）：" + "  ".join("%s %+.3f（IQR %.3f，n=%d）" % (s, np.median(D[s]), np.subtract(*np.percentile(D[s], [75, 25])), len(D[s])) for s in SIDE))
    return rel


def run_rel():
    from build_fg_refined_submission import is_color, imread
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_colqR.json"), encoding="utf-8"))
    keys = [k for k in sorted(S) if "/IR/" in k and S[k] and is_color(imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))))]
    color_rel(S, keys, imread)


def run_build(base, out, max_move):
    from build_fg_refined_submission import is_color, imread
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    keys = [k for k in sorted(S) if "/IR/" in k and S[k] and is_color(imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))))]
    rel = color_rel(S, keys, imread)
    st = collections.Counter(); mv = []
    for k in keys:
        mc = imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))).max(2).astype(np.float32)
        new, c = snap(mc, [o["points"] for o in S[k]], rel, max_move); st.update(c)
        res = []
        for o, p in zip(S[k], new):
            if p is o["points"]:
                res.append(o)
            else:
                mv.append(float(np.abs(np.asarray(order(o["points"])) - np.asarray(p)).max()))
                res.append(dict(o, points=[[round(float(x), 2), round(float(y), 2)] for x, y in p]))
        S[k] = res
    p = os.path.join(ROOT, out)
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    v = np.array(mv)
    print("%s；角點移動 平均 %.3f、中位 %.3f、最大 %.2f px；%d 片 → %s（SHA-256 %s）" % (dict(st), v.mean(), np.median(v), v.max(), len(v), out, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "val":
        run_val()
    elif sys.argv[1] == "simval":
        run_simval()
    elif sys.argv[1] == "rel":
        run_rel()
    else:
        run_build(o.get("base", "FINAL_submission_colqR.json"), o["out"], float(o.get("max_move", 1)))
