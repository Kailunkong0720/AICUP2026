"""Fit the pseudo-color palette of the color test IR images as a 1-D principal curve in RGB.

The color test images are rendered with an ironbow-like palette that is not an exact match to any
standard colormap (identify_test_ir_palette.py: ironbow median residual 10.6, inferno 18.3).  We fit
the curve from the data: a 256-node chain initialised with ironbow, alternately assigning pixels to
their nearest node and moving nodes to the (chain-smoothed) mean of their pixels.  The converged
curve is re-sampled uniformly by arc length, giving a monotone scalar for palette inversion.

Outputs (D:\\codextaiyang\\cache\\):
  test_ir_palette_curve.npy   (256, 3) RGB nodes, uniform in arc length (index 0 = coldest)
and results/test_ir_palette_curve.json with fit residuals and luminance compression diagnostics.
"""
import glob, json, os
import numpy as np
import cv2

ROOT = __import__("os").path.join(__import__("codex_paths").AICUP, "9_30_test_set", "test", "IR", "image")
CACHE = __import__("os").path.join(__import__("codex_paths").CODEX, "cache")
OUT_JSON = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "test_ir_palette_curve.json")
N = 256


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def is_color(im):
    sm = im[::4, ::4].astype(int)
    return np.abs(sm[..., 0] - sm[..., 1]).mean() + np.abs(sm[..., 1] - sm[..., 2]).mean() > 6


def ironbow(n):
    anchors = np.array([[0, 0, 0], [32, 0, 140], [204, 0, 119], [255, 165, 0], [255, 215, 0], [255, 255, 255]], float)
    pos, t = np.linspace(0, 1, len(anchors)), np.linspace(0, 1, n)
    return np.stack([np.interp(t, pos, anchors[:, c]) for c in range(3)], 1)


def nearest(pix, nodes, chunk=200_000):
    idx = np.empty(len(pix), np.int64)
    dist = np.empty(len(pix), np.float32)
    n2 = (nodes ** 2).sum(1)
    for s in range(0, len(pix), chunk):
        p = pix[s:s + chunk]
        d2 = (p ** 2).sum(1, keepdims=True) - 2 * p @ nodes.T + n2[None]
        j = d2.argmin(1)
        idx[s:s + chunk] = j
        dist[s:s + chunk] = np.sqrt(np.maximum(d2[np.arange(len(p)), j], 0))
    return idx, dist


def arclength_resample(nodes, n):
    seg = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, nodes[:, c]) for c in range(3)], 1), s[-1]


def main():
    rng = np.random.default_rng(0)
    pix = []
    for f in sorted(glob.glob(os.path.join(ROOT, "*.jpg"))):
        im = imread(f)
        if not is_color(im):
            continue
        px = im.reshape(-1, 3)[:, ::-1].astype(np.float32)          # RGB
        px = px[px.max(1) > 30]                                       # foreground only
        pix.append(px[rng.choice(len(px), min(len(px), 6000), replace=False)])
    pix = np.concatenate(pix)
    nodes = ironbow(N)
    kernel = np.array([1, 2, 3, 2, 1], np.float32)
    kernel /= kernel.sum()
    hist = []
    for it in range(40):
        idx, dist = nearest(pix, nodes)
        new = nodes.copy()
        cnt = np.bincount(idx, minlength=N)
        for c in range(3):
            sums = np.bincount(idx, weights=pix[:, c], minlength=N)
            have = cnt > 0
            new[have, c] = sums[have] / cnt[have]
            new[:, c] = np.interp(np.arange(N), np.where(have)[0], new[have, c])
        # chain smoothing keeps the curve 1-D; endpoints fixed by edge padding
        new = np.stack([np.convolve(np.pad(new[:, c], 2, mode="edge"), kernel, mode="valid") for c in range(3)], 1)
        nodes, length = arclength_resample(new, N)
        hist.append(float(np.median(dist)))
    idx, dist = nearest(pix, nodes)
    used = np.bincount(idx, minlength=N)
    lum = nodes @ np.array([0.299, 0.587, 0.114])
    dlum = np.gradient(lum)
    os.makedirs(CACHE, exist_ok=True)
    np.save(os.path.join(CACHE, "test_ir_palette_curve.npy"), nodes.astype(np.float32))
    res = {"n_pixels": int(len(pix)), "median_residual_by_iter": hist, "final_median_residual": float(np.median(dist)),
           "final_p90_residual": float(np.percentile(dist, 90)), "arc_length": float(length),
           "node_usage_quantiles": {q: int(np.searchsorted(np.cumsum(used) / used.sum(), q)) for q in [0.01, 0.1, 0.5, 0.9, 0.99]},
           "luminance_per_node_by_decile": [float(dlum[int(i * N / 10):int((i + 1) * N / 10)].mean()) for i in range(10)],
           "nodes_every_16": nodes[::16].round(1).tolist()}
    json.dump(res, open(OUT_JSON, "w"), indent=1)
    print("median residual by iter:", np.round(hist[::5], 2), "final", round(res["final_median_residual"], 2),
          "p90", round(res["final_p90_residual"], 2))
    print("pixel usage quantiles (node index):", res["node_usage_quantiles"])
    print("d(lum)/d(node) by decile:", np.round(res["luminance_per_node_by_decile"], 2))
    print("nodes every 16:\n", nodes[::16].round(0))
    # preview strip
    strip = np.repeat(nodes[None, :, ::-1].astype(np.uint8), 30, 0)
    cv2.imwrite(os.path.join(CACHE, "test_ir_palette_curve_preview.png"), cv2.resize(strip, (768, 30), interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
