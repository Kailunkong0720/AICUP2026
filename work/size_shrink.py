# -*- coding: utf-8 -*-
"""同一張影像內的面板尺寸收縮（11/7）。彩色面板幾乎都是 36 × 60.6 px，模型逐片的寬高差異可能大半是雜訊。
把每片的寬高往同張影像的中位數收縮 λ（λ=0 不動，λ=1 全部相同），中心不動。先用灰階留出圖的真實 GT 驗證，再套到彩色。
  python size_shrink.py val      灰階留出圖：GT 和預測的影像內尺寸離散、不同 λ 的 TIoU
  python size_shrink.py apply base=FINAL_x.json out=y.json lam=0.3 [only=solar_panel|hotspot]
"""
import hashlib, json, os, pickle, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from edge_bias import shift_edges


def wh(p):
    a = np.asarray(p, float)
    return float(np.ptp(a[:, 0])), float(np.ptp(a[:, 1]))


def shrink(polys, lam):
    """polys：同張影像的外框。只處理和中位數差 15% 以內的片，截斷或特殊尺寸的不動。"""
    S = np.array([wh(p) for p in polys])
    mw, mh = np.median(S, 0); out = []
    for p, (w, h) in zip(polys, S):
        if abs(w / mw - 1) > .15 or abs(h / mh - 1) > .15:
            out.append(p); continue
        dw = lam * (mw - w); dh = lam * (mh - h)
        out.append(shift_edges(p, -dw / 2, dw / 2, -dh / 2, dh / 2))
    return out


def spread(polys):
    S = np.array([wh(p) for p in polys])
    m = np.median(S, 0)
    keep = (np.abs(S[:, 0] / m[0] - 1) < .15) & (np.abs(S[:, 1] / m[1] - 1) < .15)
    return S[keep] - m if keep.sum() >= 6 else None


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
    nets = Q.load_groups("IR", ",_s192")
    state = {"close": [], "dense": []}; Dg = {"close": [], "dense": []}; Dp = {"close": [], "dense": []}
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
        ref = [r.tolist() for r in Q.refine_groups(nets, img, [np.asarray(o["points"], float) for o in f])]
        Gxy = load_gt("IR", i)
        kind = "dense" if short_side(o0) < 40 else "close"
        state[kind].append((ref, [M.to_poly(x) for x in Gxy]))
        a = spread(ref); b = spread([x for x in Gxy if len(x) == 4])
        if a is not None:
            Dp[kind].append(a)
        if b is not None:
            Dg[kind].append(b)

    def F(items, lam):
        acc = np.zeros(4)
        for ref, G in items:
            P_ = [M.to_poly(p) for p in (shrink(ref, lam) if lam and len(ref) >= 6 else ref)]
            x, s = M.tiou_image(P_, G); acc += [x, s, len(G), len(P_)]
        return 2 * (acc[0] / acc[2]) * (acc[1] / acc[3]) / (acc[0] / acc[2] + acc[1] / acc[3])
    for kind, items in state.items():
        if not items:
            continue
        g = np.concatenate(Dg[kind]); p = np.concatenate(Dp[kind])
        print("%s %d 張：影像內離散（1.4826×MAD）GT 寬 %.3f 高 %.3f；預測 寬 %.3f 高 %.3f" % (kind, len(items), 1.4826 * np.median(np.abs(g[:, 0])), 1.4826 * np.median(np.abs(g[:, 1])), 1.4826 * np.median(np.abs(p[:, 0])), 1.4826 * np.median(np.abs(p[:, 1]))))
        print("   TIoU：" + "  ".join("λ%.1f %.4f" % (l, F(items, l)) for l in (0, .2, .4, .6, .8, 1)), flush=True)


def run_apply(base, out, lam, only):
    from build_fg_refined_submission import is_color, imread
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8")); n = 0; D = []
    for k in sorted(S):
        if "/IR/" not in k or not S[k] or not is_color(imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))):
            continue
        idx = [j for j, o in enumerate(S[k]) if len(o["points"]) == 4]
        if len(idx) < 6:
            continue
        x = spread([S[k][j]["points"] for j in idx])
        if x is not None:
            D.append(x)
        new = shrink([S[k][j]["points"] for j in idx], lam)
        for j, p in zip(idx, new):
            if only and S[k][j]["label"] != only:
                continue
            S[k][j] = dict(S[k][j], points=[[round(float(a), 2), round(float(b), 2)] for a, b in p]); n += 1
    p = os.path.join(ROOT, out)
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    d = np.concatenate(D)
    print("彩色影像內離散 寬 %.3f 高 %.3f；λ %.2f、改動 %d 片 → %s（SHA-256 %s）" % (1.4826 * np.median(np.abs(d[:, 0])), 1.4826 * np.median(np.abs(d[:, 1])), lam, n, out, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "val":
        run_val()
    else:
        run_apply(o["base"], o["out"], float(o["lam"]), o.get("only"))
