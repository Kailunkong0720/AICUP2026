"""Is the foreground-boundary blur in colour test IR images the same as in grey IR images?

For points on the outer foreground boundary (threshold 20 on the brightest channel), sample the
brightest-channel profile along the boundary normal from -4 to +4 px, normalise by the panel level
(value at +4 px, inside), and average.  Also, on held-out grey val images, measure where the GT
polygon edge sits on the same profile (signed distance GT edge -> threshold crossing).
If grey-test, grey-val and colour-test profiles coincide, the masking/compression is the same and
the pad tuned on grey val transfers to colour.
"""
import glob, json, os
import numpy as np
import cv2
from scipy.ndimage import map_coordinates

SRC = __import__("codex_paths").AICUP
OFFS = np.arange(-4, 4.01, 0.5)


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def is_color(im):
    sm = im[::4, ::4].astype(int)
    return np.abs(sm[..., 0] - sm[..., 1]).mean() + np.abs(sm[..., 1] - sm[..., 2]).mean() > 6


def boundary_profiles(img, n_pts=300, rng=np.random.default_rng(0)):
    v = img.max(2).astype(np.float32)
    fg = (v > 20).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    profs = []
    for c in cnts:
        c = c.reshape(-1, 2).astype(np.float32)
        if len(c) < 60:
            continue
        for k in rng.choice(len(c), min(len(c) // 20, 30), replace=False):
            p0, p1 = c[(k - 3) % len(c)], c[(k + 3) % len(c)]
            t = p1 - p0
            if np.linalg.norm(t) < 1e-3:
                continue
            t /= np.linalg.norm(t)
            nrm = np.array([t[1], -t[0]])                     # candidate normal
            # orient the normal to point into the foreground
            q = c[k] + 3 * nrm
            if not (0 <= q[0] < v.shape[1] and 0 <= q[1] < v.shape[0]) or fg[int(q[1]), int(q[0])] == 0:
                nrm = -nrm
            xs = c[k][0] + OFFS * nrm[0]
            ys = c[k][1] + OFFS * nrm[1]
            prof = map_coordinates(v, [ys, xs], order=1, mode="nearest")
            if prof[-1] < 60:
                continue
            profs.append(prof / prof[-1])
    return profs


def main():
    out = {}
    test = sorted(glob.glob(os.path.join(SRC, r"9_30_test_set\test\IR\image\*.jpg")))
    groups = {"test_color": [], "test_gray": [], "val_gray": []}
    for f in test:
        im = imread(f)
        groups["test_color" if is_color(im) else "test_gray"].extend(boundary_profiles(im))
    ids = open(os.path.join(SRC, "work", "val_ids.txt")).read().split()
    for i in ids:
        groups["val_gray"].extend(boundary_profiles(imread(os.path.join(SRC, r"9_16_train_set\train\IR\image", i + ".jpg"))))
    print("offset (px, + = into foreground):", OFFS.tolist())
    for g, ps in groups.items():
        m = np.mean(ps, 0)
        # 10-90% transition width
        lo = np.interp(0.1, m, OFFS)
        hi = np.interp(0.9, m, OFFS)
        out[g] = {"n": len(ps), "mean_profile": m.round(3).tolist(), "w10_90": float(hi - lo),
                  "x50": float(np.interp(0.5, m, OFFS))}
        print(f"{g:11s} n={len(ps):5d} 10-90% width={hi - lo:.2f}px  50% at {out[g]['x50']:+.2f}px  "
              f"profile={np.round(m, 2)}")
    json.dump(out, open(__import__("os").path.join(__import__("codex_paths").CODEX, "results", "ir_edge_profile_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
