# -*- coding: utf-8 -*-
"""EO solar_panel 全域校準探測（11/14，使用者要求）。和 color_calib.py 同一套參數：dx, dy 整體平移；dw, dh 寬、高變化（兩側各一半）。
只動 EO 影像的 solar_panel（crack 不動 → crack 分數當對照組；EO 沒有 hotspot），其他一個位元都不動。
EO 的全域大小 / 位置只在看過的場地離線校準過（eo_size_sweep：已在最佳點）；測試是新場地，排行榜沒探測過。
  python eo_calib.py val                    留出圖（看過的場地）與沒看過 G04 的模型：每個參數的掃描曲線 → 曲率（用來從一次探測推斜率）
  python eo_calib.py build out=submission_TC_eoW.json [base=FINAL_submission_IRsp3.json] [dx=0] [dy=0] [dw=0] [dh=0]
"""
import collections, hashlib, json, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from edge_bias import shift_edges

STEPS = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)


def edges(dx, dy, dw, dh):
    return dx - dw / 2, dx + dw / 2, dy - dh / 2, dy + dh / 2


def run_val(tags=("_sp", "_s192sp", "_s256sp")):
    import quad_refine as Q
    import official_metric as M
    from geom_fg_refine_val import poly_v2, THR, load_gt
    from artifact_fix import artifacts
    from merge_fix import merge_image
    from overlap_fix import fix_image
    from ovfix_val import fg
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    grp = Q.groups()
    sets = {"seen(3 sizes)": [Q.load_net("EO", t) for t in tags], "unseenG04(_spxG04b)": [Q.load_net("EO", "_spxG04b")]}
    items = collections.defaultdict(list)
    for (m, i), objs in sorted(raw.items()):
        if m != "EO":
            continue
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], "EO")} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        img = Q.imread(os.path.join(Q.TRAIN, "EO", "image", i + ".jpg"))
        f = fg(img, o0, "EO"); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
        f, _ = merge_image(f, 1920, 1080); f, _ = fix_image(f)
        base = [o["points"] for o in f]
        G = [M.to_poly(x) for x in load_gt("EO", i)]
        g = grp.get(i, "?")
        for nm, nets in sets.items():
            if nm.startswith("unseen") and g != "G04":
                continue
            refs = [Q.refine(n, img, base, iters=1) for n in nets]
            pol = [(sum(r[k] for r in refs) / len(refs)).tolist() for k in range(len(base))]
            items[nm].append((pol, G, g))

    def f1(a):
        return 2 * (a[0] / a[2]) * (a[1] / a[3]) / (a[0] / a[2] + a[1] / a[3])

    def score(it, dx, dy, dw, dh, only=None):
        a = np.zeros(4)
        for pol, G, g in it:
            if only and g not in only:
                continue
            P = [M.to_poly([[float(np.clip(x, 0, 1920)), float(np.clip(y, 0, 1080))] for x, y in shift_edges(p, *edges(dx, dy, dw, dh))]) for p in pol]
            r, s = M.tiou_image(P, G); a += [r, s, len(G), len(P)]
        return f1(a)
    for nm, it in items.items():
        subsets = [("ALL", None)] + ([("G02 dense", {"G02"}), ("non-G02", {g for _, _, g in it} - {"G02"})] if nm.startswith("seen") else [])
        for sn, only in subsets:
            s0 = score(it, 0, 0, 0, 0, only)
            print("== %s %s  base %.4f" % (nm, sn, s0))
            for par in ("dx", "dy", "dw", "dh"):
                row = []
                for v in STEPS:
                    kw = dict(dx=0, dy=0, dw=0, dh=0); kw[par] = v
                    row.append(score(it, only=only, **kw) - s0)
                # 二次擬合：Δ ≈ b·v − c·v²（曲率 c 用來從一次探測推斜率）
                A = np.stack([np.array(STEPS), -np.array(STEPS) ** 2], 1)
                b, c = np.linalg.lstsq(A, np.array(row), rcond=None)[0]
                print("   %s %s   fit b %+.5f c %.5f" % (par, "  ".join("%+.2f:%+.4f" % (v, d) for v, d in zip(STEPS, row)), b, c), flush=True)


def run_build(base, out, dx, dy, dw, dh):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    n = 0; ar = []
    L, R, T, B = edges(dx, dy, dw, dh)
    from build_fg_refined_submission import poly
    for k in sorted(S):
        if "/EO/" not in k:
            continue
        n += 1
        new = []
        for o in S[k]:
            if o["label"] != "solar_panel":
                new.append(o)
                continue
            p = shift_edges(o["points"], L, R, T, B)
            p = [[round(float(x), 2), round(float(y), 2)] for x, y in p]   # 不裁到影像內：原檔有超出影像的點，裁切會混進第二個參數
            ar.append(poly(p).area / poly(o["points"]).area)
            new.append(dict(o, points=p))
        S[k] = new
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("EO %d 張、solar_panel %d 片：dx %+.2f dy %+.2f dw %+.2f dh %+.2f；面積比中位 %.4f → %s（SHA-256 %s）" % (
        n, len(ar), dx, dy, dw, dh, np.median(ar), out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    if sys.argv[1] == "val":
        run_val()
    else:
        o = dict(a.split("=", 1) for a in sys.argv[2:])
        run_build(o.get("base", "FINAL_submission_IRsp3.json"), o["out"], float(o.get("dx", 0)), float(o.get("dy", 0)), float(o.get("dw", 0)), float(o.get("dh", 0)))
