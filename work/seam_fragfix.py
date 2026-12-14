# -*- coding: utf-8 -*-
"""用影像本身的接縫證據找「一片面板被切成兩個框」（11/26；使用者提議：用熱像看碎片位置）。
原理（seam_calib.py 已校準：IR 灰階 / 彩色接縫 AUC .97、EO .90）：兩片真正相鄰的面板之間有框架 / 縫隙，
沿垂直交界的方向取亮度剖面，交界處會有明顯的峰或谷；同一片面板內部沒有。
規則（不看答案、不指定影像）：同一張圖兩個相鄰的 solar_panel 框（距離 < 3 px、交界重疊夠長），
  ① 合併後的外接旋轉矩形面積 = 同圖面板面積中位數的 lo～hi 倍（預設 0.7～1.35；兩片真面板會是 ~2 倍）
  ② 至少一個框面積 < 0.7 倍中位數（是碎片）
  ③ 合併後填滿外接矩形 ≥ 0.9（兩塊拼起來是一個矩形）
  ④ 交界處接縫分數 < 門檻（calib 模式用訓練 GT 定：真接縫的 1% 分位數以下）
  ⑤ 格子一致（lattice_ok）：旁邊一欄 / 一排有框剛好涵蓋合併範圍，且旁邊在切開位置沒有分界
→ 兩個框換成合併後的外接旋轉矩形（標籤 solar_panel）。
用法：python seam_fragfix.py calib            → seam_fragfix_calib.json（各類影像的門檻）
      python seam_fragfix.py scan base=<提交檔> [out=<輸出>] [kinds=EO,IRgray_close,IRgray_dense,IRcol_dense]
"""
import collections, json, os, random, sys
import numpy as np
import cv2
from shapely.geometry import Polygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from seam_calib import gray, kind_of
from grid_smooth import order
from edge_share import pairs_of


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def rect_corners(g):
    """外接旋轉矩形四角 TL,TR,BR,BL。"""
    r = g.minimum_rotated_rectangle
    return order(np.array(r.exterior.coords)[:4])


def axis_profile(img, R, axis, n=64, m=24):
    """R = TL,TR,BR,BL；axis = 0 沿 TL→TR、1 沿 TL→BL 取 n 點，另一方向中間 80% 取 m 點平均。"""
    TL, TR, BR, BL = [np.asarray(p, np.float32) for p in R]
    A_, B_ = (TR - TL, BL - TL) if axis == 0 else (BL - TL, TR - TL)
    t = (np.arange(n) + 0.5) / n; s = (np.arange(m) + 0.5) / m * 0.8 + 0.1
    P = TL[None, None] + A_[None, None] * t[:, None, None] + B_[None, None] * s[None, :, None]
    v = cv2.remap(img, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    return v.mean(1)


def seam_at(img, R, axis, frac, n=64):
    p = axis_profile(img, R, axis, n)
    c = int(round(frac * n)); w = max(1, int(round(0.04 * n)))
    core = p[max(0, c - w): c + w + 1]
    lo, hi = int(0.1 * n), int(0.9 * n)
    ref = np.median(p[lo:hi]); sd = p[lo:hi].std() + 1e-3
    return float(max(core.max() - ref, ref - core.min()) / sd)


def split_geom(ga, gb):
    """合併外接矩形、分割軸與交界位置（0～1）。"""
    U = unary_union([ga, gb]); R = rect_corners(U)
    TL, TR, BR, BL = R
    best = None
    for axis, (o, d) in enumerate(((TL, TR - TL), (TL, BL - TL))):
        L = np.linalg.norm(d); u = d / max(L, 1e-6)
        pa = np.dot(np.array(ga.centroid.coords[0]) - o, u) / L; pb = np.dot(np.array(gb.centroid.coords[0]) - o, u) / L
        sep = abs(pa - pb)
        if best is None or sep > best[0]:
            inter = ga.buffer(2).intersection(gb.buffer(2))
            if inter.is_empty:
                return None
            f = np.dot(np.array(inter.centroid.coords[0]) - o, u) / L
            best = (sep, axis, float(f))
    return U, R, best[1], best[2]


def lattice_ok(R, axis, split, others, tol=0.12, span=0.85):
    """格子一致（11/26 目視後加）：在合併矩形的座標系裡，看旁邊一欄 / 一排的框。
    要求：① 旁邊至少一個框在合併方向上涵蓋合併範圍 ≥ span（兩端都在 tol 內）；② 旁邊沒有任何框的邊落在切開位置 ±tol 內
    （有的話代表那裡是真的排 / 欄分界 → 是兩片真面板）。"""
    TL, TR, BR, BL = [np.asarray(p, float) for p in R]
    A_, B_ = (TR - TL, BL - TL) if axis == 0 else (BL - TL, TR - TL)
    La, Lb = np.linalg.norm(A_), np.linalg.norm(B_); ua, ub = A_ / La, B_ / Lb
    full = edge = False
    for g in others:
        P = np.array(g.exterior.coords)[:-1] - TL
        u = P @ ua / La; v = P @ ub / Lb
        u0, u1, v0, v1 = u.min(), u.max(), v.min(), v.max()
        if v1 < -1.6 or v0 > 2.6 or (v0 < 0.9 and v1 > 0.1):      # 只看旁邊（不重疊）的一欄 / 一排
            continue
        if min(u1, 1) - max(u0, 0) < 0.5:                          # 和合併範圍沿合併方向重疊不到一半
            continue
        if abs(u0 - split) < tol or abs(u1 - split) < tol:
            edge = True
        if u0 < tol and u1 > 1 - tol and (u1 - u0) < 1 + 2 * tol and (u1 - u0) > span:
            full = True
    return full and not edge


def calib():
    rng = random.Random(0); res = collections.defaultdict(lambda: {"seam": [], "frag": []})
    base = os.path.join(ROOT, "9_16_train_set", "train")
    for mod, imdir, force in (("EO", os.path.join(base, "EO", "image"), None), ("IR", os.path.join(base, "IR", "image"), None),
                              ("IR", os.path.join(HERE, "color_val", "IR"), "IRcol")):
        names = sorted(os.listdir(os.path.join(base, mod, "label"))); rng.shuffle(names)
        for fn in names[:220]:
            d = json.load(open(os.path.join(base, mod, "label", fn), encoding="utf-8"))
            ip = os.path.join(imdir, fn[:-5] + ".jpg")
            if not os.path.exists(ip):
                continue
            Qs = [order(s["points"]) for s in d["shapes"] if s["label"] in ("solar_panel", "hotspot") and len(s["points"]) == 4]
            if len(Qs) < 4:
                continue
            Qs = np.array(Qs, np.float32); img = gray(ip); kd = force or kind_of(mod, ip)
            # 真接縫：相鄰兩片 GT 的交界
            prs = list(pairs_of(Qs)); rng.shuffle(prs)
            for a, b, t in prs[:15]:
                sg = split_geom(poly(Qs[a]), poly(Qs[b]))
                if sg:
                    res[kd]["seam"].append(seam_at(img, sg[1], sg[2], sg[3]))
            # 假碎片：單片 GT 在 20%～80% 任一軸位置切開（內部沒有面板間接縫）
            for q in Qs[rng.sample(range(len(Qs)), min(15, len(Qs)))]:
                R = order(q); axis = rng.randrange(2); f = rng.uniform(0.2, 0.8)
                res[kd]["frag"].append(seam_at(img, R, axis, f))
    out = {}
    for kd, r in res.items():
        s, f = np.array(r["seam"]), np.array(r["frag"])
        thr = float(np.percentile(s, 1))
        out[kd] = dict(n_seam=len(s), n_frag=len(f), seam_p1=round(thr, 3), seam_med=round(float(np.median(s)), 2),
                       frag_med=round(float(np.median(f)), 2), frag_below_thr=round(float((f < thr).mean()), 3))
        print(kd, out[kd], flush=True)
    json.dump(out, open(os.path.join(HERE, "seam_fragfix_calib.json"), "w"), indent=1)


def scan(base, out=None, kinds="EO,IRgray_close,IRgray_dense,IRcol_dense", lo=0.7, hi=1.35):
    kinds = set(kinds.split(","))
    C = json.load(open(os.path.join(HERE, "seam_fragfix_calib.json")))
    K = json.load(open(os.path.join(HERE, "test_kinds.json")))
    B = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    S = json.loads(json.dumps(B)); found = []; st = collections.Counter()
    for k in sorted(B):
        if K[k] not in kinds:
            continue
        kd = "EO" if K[k] == "EO" else ("IRcol" if K[k] == "IRcol_dense" else "IRgray")
        thr = C[kd]["seam_p1"]
        idx = [i for i, o in enumerate(B[k]) if o["label"] == "solar_panel" and len(o["points"]) >= 3]
        G = {i: poly(B[k][i]["points"]) for i in idx}
        allpan = [poly(o["points"]).area for o in B[k] if o["label"] in ("solar_panel", "hotspot")]
        if len(allpan) < 4:
            continue
        med = float(np.median(allpan)); img = None; used = set(); merges = []
        cand = []
        for a in idx:
            for b in idx:
                if b <= a or G[a].distance(G[b]) > 3:
                    continue
                if min(G[a].area, G[b].area) >= 0.7 * med:
                    continue
                U = unary_union([G[a], G[b]]); R = U.minimum_rotated_rectangle
                if not (lo * med <= R.area <= hi * med) or U.area / max(R.area, 1e-6) < 0.9:
                    continue
                cand.append((a, b))
        for a, b in cand:
            if a in used or b in used:
                continue
            if img is None:
                img = gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
            sg = split_geom(G[a], G[b])
            if sg is None:
                continue
            sc = seam_at(img, sg[1], sg[2], sg[3])
            st["候選"] += 1
            if sc >= thr:
                st["有接縫（不合併）"] += 1; continue
            others = [poly(o["points"]) for i, o in enumerate(B[k]) if i not in (a, b) and o["label"] in ("solar_panel", "hotspot") and len(o["points"]) >= 3]
            if not lattice_ok(sg[1], sg[2], sg[3], others):
                st["格子不一致（不合併）"] += 1; continue
            used.update((a, b)); merges.append((a, b, sg[1], sc))
        if merges:
            drop = {i for a, b, _, _ in merges for i in (a, b)}
            S[k] = [o for i, o in enumerate(B[k]) if i not in drop] + \
                   [{"label": "solar_panel", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in R]} for _, _, R, _ in merges]
            for a, b, R, sc in merges:
                found.append(dict(img=k, a=a, b=b, seam=round(sc, 3), area_a=round(G[a].area / med, 2), area_b=round(G[b].area / med, 2), kind=K[k]))
            st["合併"] += len(merges)
    print(dict(st)); print("影像", len({f["img"] for f in found}), collections.Counter(f["kind"] for f in found))
    json.dump(found, open(os.path.join(HERE, "seam_fragfix_found.json"), "w"), ensure_ascii=False, indent=1)
    if out:
        import hashlib
        json.dump(S, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False)
        print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(os.path.join(ROOT, out), "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "calib":
        calib()
    else:
        scan(o.get("base", "FINAL_submission_AUTO_OBBT_EOP_FF26LI.json"), o.get("out"), o.get("kinds", "EO,IRgray_close,IRgray_dense,IRcol_dense"))
