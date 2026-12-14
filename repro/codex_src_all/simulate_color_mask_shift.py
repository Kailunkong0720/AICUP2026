"""Estimate the foreground-boundary shift that palette rendering + JPEG causes in colour IR images.

Colour test images are colourised first and masked afterwards (background is pure 0,0,0, not the
palette's darkest colour), then JPEG-compressed.  Simulate that on held-out grey val images:
  mask M        = grey foreground (> 20)
  colourise     = palette LUT (fitted to the colour test images, binned by luminance) applied to the
                  panel pixels stretched into the index range the colour test panels occupy
  re-encode     = JPEG at the colour test images' estimated quality, 4:2:0
Compare the colour foreground (max channel > 20) with the grey one after the same re-encode: the mean
boundary shift (area difference / perimeter) tells how much the colour pad should differ from the
grey pad.  Also reruns the val geometry evaluation on the simulated colour images directly.
"""
import glob, io, json, os, pickle, sys
import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom_fg_refine_val import poly_v2, THR, SRC, CACHE, load_gt
from fg_refine import refine_image
from tiou_metric import f1_single_class


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def is_color(im):
    sm = im[::4, ::4].astype(int)
    return np.abs(sm[..., 0] - sm[..., 1]).mean() + np.abs(sm[..., 1] - sm[..., 2]).mean() > 6


def jpeg_quality(path):
    q = Image.open(path).quantization
    lum = np.array(q[0])
    # standard IJG luminance table at quality 50
    std = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99])
    s = np.median(lum.reshape(-1) * 100.0 / std)
    return int(round(100 - s / 2)) if s <= 100 else int(round(5000 / s))


def palette_lut(color_files):
    pix = []
    rng = np.random.default_rng(0)
    for f in color_files:
        px = imread(f).reshape(-1, 3).astype(np.float32)
        px = px[px.max(1) > 30]
        pix.append(px[rng.choice(len(px), min(len(px), 5000), replace=False)])
    pix = np.concatenate(pix)
    lum = pix @ np.array([0.114, 0.587, 0.299], np.float32)
    lut = np.zeros((256, 3), np.float32)
    have = np.zeros(256, bool)
    for v in range(256):
        sel = pix[np.abs(lum - v) < 1.5]
        if len(sel) >= 20:
            lut[v], have[v] = np.median(sel, 0), True
    xs = np.where(have)[0]
    for c in range(3):
        lut[:, c] = np.interp(np.arange(256), xs, lut[xs, c])
    # index range actually used by colour test panels (luminance 5th..99.5th percentile)
    return np.clip(lut, 0, 255).astype(np.uint8), np.percentile(lum, [5, 99.5])


def encode(img, q, subsampling):
    buf = io.BytesIO()
    Image.fromarray(img[..., ::-1] if img.ndim == 3 else img).save(buf, "JPEG", quality=q, subsampling=subsampling)
    return cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def main():
    test = sorted(glob.glob(os.path.join(SRC, r"9_30_test_set\test\IR\image\*.jpg")))
    color_files = [f for f in test if is_color(imread(f))]
    gray_files = [f for f in test if f not in set(color_files)]
    qc = int(np.median([jpeg_quality(f) for f in color_files[:40]]))
    qg = int(np.median([jpeg_quality(f) for f in gray_files[:40]]))
    sub_c = Image.open(color_files[0]).layer if hasattr(Image.open(color_files[0]), "layer") else None
    print("estimated JPEG quality: colour", qc, "grey", qg, "| colour layers", sub_c)
    lut, (lo_idx, hi_idx) = palette_lut(color_files)
    print("colour test panel luminance range used:", round(lo_idx), round(hi_idx))
    ids = open(os.path.join(SRC, "work", "val_ids.txt")).read().split()
    raw = pickle.load(open(CACHE, "rb"))
    shifts, sim = [], {}
    for i in ids:
        g = imread(os.path.join(SRC, r"9_16_train_set\train\IR\image", i + ".jpg"))
        gray = g[..., 0].astype(np.float32)
        M = gray > 20
        vals = gray[M]
        a, b = np.percentile(vals, [1, 99.5]) if vals.size > 100 else (0, 255)
        idx = np.clip((gray - a) / (b - a + 1e-6) * (hi_idx - lo_idx) + lo_idx, 0, 255).astype(np.uint8)
        col = lut[idx]
        col[~M] = 0
        col_j = encode(col, qc, 2)                                   # 4:2:0
        gry_j = encode(np.where(M, gray, 0).astype(np.uint8), qg, 2)
        fc = col_j.max(2) > 20
        fg_ = gry_j.max(2) > 20
        per = cv2.findContours(M.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
        perim = sum(cv2.arcLength(c, True) for c in per)
        shifts.append(((fc.sum() - fg_.sum()) / max(perim, 1), (fc.sum() - M.sum()) / max(perim, 1),
                       (fg_.sum() - M.sum()) / max(perim, 1)))
        sim[i] = col_j
    s = np.array(shifts)
    print("mean boundary shift (px, + = foreground grows): colour vs grey re-encode %.3f | colour vs M %.3f | grey vs M %.3f"
          % tuple(s.mean(0)))
    # geometry evaluation on the simulated colour images with several pads
    gt = {i: load_gt("IR", i) for i in ids}
    for pad in (0.5, 0.75, 1.0, 1.25):
        pred = {}
        for i in ids:
            objs = [o for o in raw[("IR", i)] if o["conf"] >= THR[o["label"]]]
            polys = [p for p in (poly_v2(o["xy"], "IR") for o in objs) if p]
            ref = refine_image(sim[i], polys, None, thr=20, mode="clip", overlap="nearest", pad=pad)
            pred[i] = [p for p in ref if p is not None]
        f1, R, P, nP, nG = f1_single_class(pred, gt)
        print(f"simulated colour, pad {pad}: IR F1 {f1:.4f} (R {R:.4f} P {P:.4f})", flush=True)


if __name__ == "__main__":
    main()
