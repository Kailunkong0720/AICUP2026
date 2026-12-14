"""Describe the RGB cloud of color test IR foreground pixels: median/IQR of R and B per G value,
and median/IQR of B per R value inside the low-G region.  Used to choose a palette inversion."""
import glob, os
import numpy as np
import cv2

ROOT = __import__("os").path.join(__import__("codex_paths").AICUP, "9_30_test_set", "test", "IR", "image")


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def is_color(im):
    sm = im[::4, ::4].astype(int)
    return np.abs(sm[..., 0] - sm[..., 1]).mean() + np.abs(sm[..., 1] - sm[..., 2]).mean() > 6


rng = np.random.default_rng(0)
pix = []
for f in sorted(glob.glob(os.path.join(ROOT, "*.jpg"))):
    im = imread(f)
    if is_color(im):
        px = im.reshape(-1, 3)[:, ::-1].astype(np.int32)
        px = px[px.max(1) > 30]
        pix.append(px[rng.choice(len(px), min(len(px), 6000), replace=False)])
pix = np.concatenate(pix)
R, G, B = pix.T
print("pixels", len(pix))
print("G quantiles", np.percentile(G, [1, 5, 25, 50, 75, 95, 99]).round())
print(" G  |  n   | R med (IQR)    | B med (IQR)")
for g0 in list(range(0, 40, 5)) + list(range(40, 256, 16)):
    m = (G >= g0) & (G < g0 + (5 if g0 < 40 else 16))
    if m.sum() < 50:
        continue
    r, b = R[m], B[m]
    print(f"{g0:3d} | {m.sum():6d} | {np.median(r):5.0f} ({np.percentile(r,25):3.0f}-{np.percentile(r,75):3.0f}) "
          f"| {np.median(b):5.0f} ({np.percentile(b,25):3.0f}-{np.percentile(b,75):3.0f})")
low = G < 20
print("\nlow-G region (G<20): R bins -> B")
for r0 in range(30, 256, 16):
    m = low & (R >= r0) & (R < r0 + 16)
    if m.sum() < 50:
        continue
    b = B[m]
    print(f"R {r0:3d} | {m.sum():6d} | B {np.median(b):5.0f} ({np.percentile(b,25):3.0f}-{np.percentile(b,75):3.0f})")
