"""Identify the pseudo-color palette used by the color test IR images.

Collect foreground pixels of every pseudo-color test IR image and measure, for each candidate
colormap, the distance from each pixel to the nearest entry of a dense 1024-step LUT.  The true
palette should leave only JPEG-level residuals.  Also reports how luminance (the conversion the
pipeline used so far) compresses the scalar at the hot end.

Read-only on C:\\AICUP_太陽面板; writes results/test_ir_palette_identification.json.
"""
import glob, json, os
import numpy as np
import cv2
import matplotlib

ROOT = __import__("os").path.join(__import__("codex_paths").AICUP, "9_30_test_set", "test", "IR", "image")
OUT = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "test_ir_palette_identification.json")
N_LUT = 1024


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def is_color(im):
    sm = im[::4, ::4].astype(int)
    return np.abs(sm[..., 0] - sm[..., 1]).mean() + np.abs(sm[..., 1] - sm[..., 2]).mean() > 6


def ironbow_lut(n):
    # FLIR-style ironbow approximated by its commonly published anchor colours (RGB)
    anchors = np.array([[0, 0, 0], [32, 0, 140], [204, 0, 119], [255, 165, 0], [255, 215, 0], [255, 255, 255]], float)
    pos = np.linspace(0, 1, len(anchors))
    t = np.linspace(0, 1, n)
    return np.stack([np.interp(t, pos, anchors[:, c]) for c in range(3)], 1)


def candidate_luts():
    luts = {}
    for name in ["inferno", "magma", "hot", "afmhot", "gist_heat", "plasma", "turbo", "jet"]:
        cm = matplotlib.colormaps[name]
        luts[name] = cm(np.linspace(0, 1, N_LUT))[:, :3] * 255.0
    luts["ironbow_approx"] = ironbow_lut(N_LUT)
    return luts


def main():
    rng = np.random.default_rng(0)
    pix = []
    files = sorted(glob.glob(os.path.join(ROOT, "*.jpg")))
    n_color = 0
    for f in files:
        im = imread(f)
        if not is_color(im):
            continue
        n_color += 1
        px = im.reshape(-1, 3)[:, ::-1].astype(np.float32)          # -> RGB
        px = px[px.max(1) > 30]                                       # drop black background
        pix.append(px[rng.choice(len(px), min(len(px), 4000), replace=False)])
    pix = np.concatenate(pix)
    res = {"n_color_images": n_color, "n_pixels": int(len(pix)), "candidates": {}}
    for name, lut in candidate_luts().items():
        d2 = ((pix[:, None, :] - lut[None, ::4, :]) ** 2).sum(-1)    # coarse search on 256 entries
        idx = d2.argmin(1) * 4
        # refine on the dense LUT around the coarse index
        best = np.full(len(pix), np.inf)
        best_idx = idx.copy()
        for off in range(-4, 5):
            j = np.clip(idx + off, 0, N_LUT - 1)
            dd = ((pix - lut[j]) ** 2).sum(-1)
            m = dd < best
            best[m], best_idx[m] = dd[m], j[m]
        dist = np.sqrt(best)
        res["candidates"][name] = {"median_dist": float(np.median(dist)), "p90_dist": float(np.percentile(dist, 90)),
                                   "mean_dist": float(dist.mean())}
    ranked = sorted(res["candidates"].items(), key=lambda kv: kv[1]["median_dist"])
    res["best"] = ranked[0][0]
    # hot-end compression of luminance vs palette scalar for the best palette
    lut = candidate_luts()[res["best"]]
    t = np.linspace(0, 1, N_LUT)
    lum = lut @ np.array([0.299, 0.587, 0.114])
    slope = np.gradient(lum, t)
    res["luminance_slope_by_scalar_decile"] = [float(slope[int(i * N_LUT / 10):int((i + 1) * N_LUT / 10)].mean())
                                               for i in range(10)]
    json.dump(res, open(OUT, "w"), indent=1)
    for name, v in ranked:
        print(f"{name:16s} median={v['median_dist']:.2f} p90={v['p90_dist']:.2f} mean={v['mean_dist']:.2f}")
    print("best:", res["best"])
    print("d(luminance)/d(scalar) by decile:", np.round(res["luminance_slope_by_scalar_decile"], 1))


if __name__ == "__main__":
    main()
