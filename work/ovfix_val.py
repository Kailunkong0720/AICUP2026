# -*- coding: utf-8 -*-
"""overlap_fix.py 的留出驗證（10/29）：104 張驗證圖（Codex 快取 D:\\codextaiyang\\cache\\geom_val_raw.pkl，
runs/IR、runs/EO 預測，沒看過驗證圖）。流程照正式檔：poly_v2 → 前景裁切（EO 0.5、灰階近拍 0.5、密集 1.0、彩色 0.5 只裁不擴）
→ artifact_fix → merge_fix → overlap_fix。比較官方 solar_panel 類 TIoU（標籤合併、只看外框）。
用法：python ovfix_val.py
"""
import os, sys, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from geom_fg_refine_val import poly_v2, THR, load_gt, imread
from fg_refine import refine_image
from build_fg_refined_submission import is_color, short_side, poly
import official_metric as M
from artifact_fix import artifacts
from merge_fix import merge_image
from overlap_fix import fix_image


def fg(img, objs, mod):
    if mod == "EO":
        pad, trim = 0.5, False
    elif is_color(img):
        pad, trim = 0.5, True
    elif short_side(objs) < 40:
        pad, trim = 1.0, False
    else:
        pad, trim = 0.5, False
    ref = refine_image(img, [o["points"] for o in objs], None, thr=20, mode="clip", overlap="nearest", pad=pad, trim_only=trim)
    new = []
    for o, r in zip(objs, ref):
        if r is None or len(r) < 3 or poly(r).area <= 0:
            if o["label"] == "solar_panel":
                continue
            new.append(o); continue
        new.append(dict(o, points=r))
    return new


def score_img(objs, gt):
    return M.tiou_image([M.to_poly(o["points"]) for o in objs], [M.to_poly(g) for g in gt])


def f1(D, G):
    R = S = nG = nP = 0
    for k in G:
        r, s = score_img(D[k], G[k]); R += r; S += s; nG += len(G[k]); nP += len(D[k])
    Rc, Pc = R / nG, S / nP
    return 2 * Rc * Pc / (Rc + Pc)


def main():
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb"))
    for mod, (W, H) in (("EO", (1920, 1080)), ("IR", (640, 512))):
        V = {n: {} for n in ("raw", "raw_ov", "fg", "fg_am", "fg_am_ov")}; G = {}; nch = {"raw_ov": [], "fg_am_ov": []}
        for (m, i), objs in sorted(raw.items()):
            if m != mod:
                continue
            o0 = [{"label": o["label"], "points": poly_v2(o["xy"], mod)} for o in objs if o["conf"] >= THR[o["label"]]]
            o0 = [o for o in o0 if o["points"]]
            img = imread(os.path.join(ROOT, "9_16_train_set", "train", mod, "image", i + ".jpg"))
            G[i] = load_gt(mod, i)
            V["raw"][i] = o0
            V["raw_ov"][i], ch = fix_image(o0); nch["raw_ov"] += [(i, w) for _, w in ch]
            f = fg(img, o0, mod); V["fg"][i] = f
            d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]
            f, _ = merge_image(f, W, H); V["fg_am"][i] = f
            V["fg_am_ov"][i], ch = fix_image(f); nch["fg_am_ov"] += [(i, w) for _, w in ch]
        s = {n: f1(V[n], G) for n in V}
        print("%s %d 張：raw %.5f → +ovfix %.5f（%d 處 %s）| fg %.5f → +arti+merge %.5f → +ovfix %.5f（%d 處 %s）" % (
            mod, len(G), s["raw"], s["raw_ov"], len(nch["raw_ov"]), nch["raw_ov"], s["fg"], s["fg_am"], s["fg_am_ov"],
            len(nch["fg_am_ov"]), nch["fg_am_ov"]))
        for a, b in (("raw", "raw_ov"), ("fg_am", "fg_am_ov")):
            for i in sorted({i for i, _ in nch[b]}):
                print("   %s %s：r,s %s → %s" % (b, i, tuple(round(x, 3) for x in score_img(V[a][i], G[i])),
                                                tuple(round(x, 3) for x in score_img(V[b][i], G[i]))))


if __name__ == "__main__":
    main()
