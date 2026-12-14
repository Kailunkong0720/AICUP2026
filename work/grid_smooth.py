# -*- coding: utf-8 -*-
"""列 / 行共線平滑（11/5）。陣列裡同一列面板的上下邊、同一行面板的左右邊本來就近乎同一條直線；每片外框各自的小誤差可以用同列 / 同行一起擬合的直線壓低。
和 dense_regrid 的等分格子不同：不假設面板等寬，也保留面板之間的間隙，只修正邊緣垂直於直線方向的誤差。
  1. 只處理 4 點、矩形度 ≥ 0.85 的框；依相鄰關係（右鄰、下鄰）把框串成列與行
  2. 成員 ≥ 3 片的列：上邊、下邊各擬合一條直線；行：左邊、右邊各一條（穩健擬合，去掉殘差大者再擬合一次）
  3. 角點沿法線往直線移動 lam 倍；殘差 > 1.5 px 的邊不動（可能是真的不齊）
用法：
  python grid_smooth.py val          留出圖真實 GT（灰階，修正後外框）：平滑前後官方 TIoU，依密集 / 近拍
  python grid_smooth.py simval       模擬彩色留出圖（彩色模型輸出）
  python grid_smooth.py build base=FINAL_submission_colqR.json out=submission_TC_colqG.json [lam=1]    只平滑彩色影像
"""
import collections, hashlib, json, os, pickle, sys
import numpy as np
import cv2
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))


def order(q):
    q = np.asarray(q, np.float64); c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), 0)            # TL, TR, BR, BL


def rect_ok(q):
    p = Polygon(q)
    if not p.is_valid or p.area <= 0:
        return False
    return p.area / max(p.minimum_rotated_rectangle.area, 1e-6) >= .85


def groups_from(links, n):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in links:
        parent[find(a)] = find(b)
    g = collections.defaultdict(list)
    for i in range(n):
        g[find(i)].append(i)
    return [v for v in g.values() if len(v) >= 3]


def fit_line(pts, axis):
    """axis=0：y = a + b·x（水平邊）；axis=1：x = a + b·y（垂直邊）。兩輪穩健擬合。回傳 (a, b)。"""
    t, v = pts[:, axis], pts[:, 1 - axis]
    k = np.ones(len(t), bool)
    for _ in range(2):
        b, a = np.polyfit(t[k], v[k], 1)
        r = v - (a + b * t)
        s = max(1.4826 * np.median(np.abs(r[k])), .25)
        k2 = np.abs(r) <= 2.5 * s
        if k2.sum() < 4:
            break
        k = k2
    return a, b


def smooth(polys, lam=1.0, tol=1.5):
    """polys：一張圖的點列表；回傳同順序新點列表（非 4 點或形狀不好的不動）與統計。"""
    idx = [i for i, p in enumerate(polys) if len(p) == 4 and rect_ok(p)]
    out = [np.asarray(p, np.float64).copy() for p in polys]
    st = collections.Counter()
    if len(idx) < 4:
        return [p.tolist() for p in out], st
    Q = np.array([order(polys[i]) for i in idx])
    C = Q.mean(1)
    W = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1); H = np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1)
    U = (Q[:, 1] - Q[:, 0]) / W[:, None]; V = (Q[:, 3] - Q[:, 0]) / H[:, None]
    right, down = [], []
    for a in range(len(idx)):
        d = C - C[a]
        pu, pv = (d * U[a]).sum(1), (d * V[a]).sum(1)
        for b in np.where((pu > .7 * W[a]) & (pu < 1.4 * W[a]) & (np.abs(pv) < .35 * H[a]))[0]:
            right.append((a, int(b)))
        for b in np.where((pv > .7 * H[a]) & (pv < 1.4 * H[a]) & (np.abs(pu) < .35 * W[a]))[0]:
            down.append((a, int(b)))
    new = Q.copy()
    for g in groups_from(right, len(idx)):
        for c1, c2 in ((0, 1), (3, 2)):                        # 上邊 TL-TR、下邊 BL-BR
            pts = Q[g][:, [c1, c2]].reshape(-1, 2)
            a, b = fit_line(pts, 0)
            for i in g:
                for c in (c1, c2):
                    r = (a + b * Q[i, c, 0]) - Q[i, c, 1]
                    if abs(r) <= tol:
                        new[i, c, 1] = Q[i, c, 1] + lam * r; st["moved"] += 1
                    else:
                        st["outlier"] += 1
    for g in groups_from(down, len(idx)):
        for c1, c2 in ((0, 3), (1, 2)):                        # 左邊 TL-BL、右邊 TR-BR
            pts = Q[g][:, [c1, c2]].reshape(-1, 2)
            a, b = fit_line(pts, 1)
            for i in g:
                for c in (c1, c2):
                    r = (a + b * Q[i, c, 1]) - Q[i, c, 0]
                    if abs(r) <= tol:
                        new[i, c, 0] = Q[i, c, 0] + lam * r; st["moved"] += 1
                    else:
                        st["outlier"] += 1
    for k, i in enumerate(idx):
        out[i] = new[k]
    return [p.tolist() for p in out], st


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
    acc = collections.defaultdict(lambda: np.zeros(4))
    for (m, i), objs in sorted(raw.items()):
        if m != "IR":
            continue
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], "IR")} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        if not o0:
            continue
        img = Q.imread(os.path.join(Q.TRAIN, "IR", "image", i + ".jpg"))
        f = fg(img, o0, "IR"); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
        f, _ = merge_image(f, 640, 512); f, _ = fix_image(f)
        ref = [r.tolist() for r in Q.refine_groups(grp, img, [np.asarray(o["points"], float) for o in f])]
        G = [M.to_poly(x) for x in load_gt("IR", i)]
        kind = "dense" if short_side(o0) < 40 else "close"
        variants = {"未平滑": ref, "lam 0.5": smooth(ref, .5)[0], "lam 1.0": smooth(ref, 1.0)[0], "lam 1 tol .75": smooth(ref, 1.0, .75)[0]}
        for nm, pl in variants.items():
            r, s = M.tiou_image([M.to_poly(p) for p in pl], G)
            acc[(kind, nm)] += [r, s, len(G), len(pl)]; acc[("全部", nm)] += [r, s, len(G), len(pl)]
    for kind in ("全部", "dense", "close"):
        print("%-6s %s" % (kind, "  ".join("%s %.4f" % (nm, f1(acc[(kind, nm)])) for nm in ("未平滑", "lam 0.5", "lam 1.0", "lam 1 tol .75"))))


def run_simval():
    import color_refine as CR
    import quad_refine as Q
    import official_metric as M
    from color_fgfix import trim
    from geom_fg_refine_val import poly_v2, THR, load_gt
    lut, lo, hi, q = CR.get_lut()
    ids = sorted(open(os.path.join(HERE, "val_ids.txt")).read().split())
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb")); g = Q.groups()
    nets = [[CR.load_col(t)] for t in ("", "_s192")]
    acc = collections.defaultdict(lambda: np.zeros(4))
    for i in ids:
        polys = [p for p in (poly_v2(o["xy"], "IR") for o in raw.get(("IR", i), []) if o["conf"] >= THR[o["label"]]) if p]
        if not polys:
            continue
        img = Q.imread(os.path.join(Q.TRAIN, "IR", "image", i + ".jpg")); G = [M.to_poly(x) for x in load_gt("IR", i)]
        sim = CR.sim_color(img, CR.gt_polys("IR", i), lut, lo, hi, q)
        base = [p for p in trim(sim, polys, .5, False) if p is not None]
        ref = [r.tolist() for r in Q.refine_groups(nets, CR.maxchan(sim), [np.asarray(p, float) for p in base])]
        kind = "G02" if g.get(i) == "G02" else "其他"
        for nm, pl in (("未平滑", ref), ("lam 0.5", smooth(ref, .5)[0]), ("lam 1.0", smooth(ref, 1.0)[0])):
            r, s = M.tiou_image([M.to_poly(p) for p in pl], G)
            acc[(kind, nm)] += [r, s, len(G), len(pl)]; acc[("全部", nm)] += [r, s, len(G), len(pl)]
    for kind in ("全部", "G02", "其他"):
        print("%-5s %s" % (kind, "  ".join("%s %.4f" % (nm, f1(acc[(kind, nm)])) for nm in ("未平滑", "lam 0.5", "lam 1.0"))))


def run_build(base, out, lam):
    from build_fg_refined_submission import is_color, imread
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    st = collections.Counter(); mv = []; n = 0
    for k in sorted(S):
        if "/IR/" not in k or not S[k] or not is_color(imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))):
            continue
        n += 1
        new, c = smooth([o["points"] for o in S[k]], lam); st.update(c)
        res = []
        for o, p in zip(S[k], new):
            a = np.asarray(o["points"], float); b = np.asarray(p, float)
            mv.append(float(np.abs(a - b).max()) if a.shape == b.shape else 0.0)
            res.append(dict(o, points=[[round(float(x), 2), round(float(y), 2)] for x, y in p]) if np.abs(a - b).max() > 0 else o)
        S[k] = res
    p = os.path.join(ROOT, out)
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    v = np.array(mv)
    print("彩色 %d 張：%s；角點移動 平均 %.3f、中位 %.3f、最大 %.2f px → %s（SHA-256 %s）" % (n, dict(st), v.mean(), np.median(v), v.max(), out, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "val":
        run_val()
    elif sys.argv[1] == "simval":
        run_simval()
    else:
        run_build(o.get("base", "FINAL_submission_colqR.json"), o["out"], float(o.get("lam", 1)))
