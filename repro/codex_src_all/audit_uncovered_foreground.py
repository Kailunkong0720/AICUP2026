"""Find foreground regions not covered by any polygon of the current best submission (possible missed
modules).  For each image type: connected components of (foreground minus dilated polygon union),
their area relative to the image's median module area, and a montage of the largest ones."""
import json, os, sys
import numpy as np
import cv2
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fg_refine import foreground

SRC = __import__("codex_paths").AICUP
BEST = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "submission_pv_a0257_top17_fg_eo0.5_irc0.5_irdorig_colorig.json")
OUT_DIR = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "uncovered_fg")


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def is_color(im):
    sm = im[::4, ::4].astype(int)
    return np.abs(sm[..., 0] - sm[..., 1]).mean() + np.abs(sm[..., 1] - sm[..., 2]).mean() > 6


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sub = json.load(open(BEST, encoding="utf-8"))
    rows, crops = [], []
    for key, objs in sub.items():
        mod = key.split("/")[1]
        img = imread(os.path.join(SRC, "9_30_test_set", key.replace("/", os.sep)))
        kind = "EO" if mod == "EO" else ("IR_color" if is_color(img) else "IR_gray")
        fg = foreground(img, 20)
        cover = np.zeros(fg.shape, np.uint8)
        areas = []
        for o in objs:
            pts = np.round(np.asarray(o["points"], np.float32) * 4).astype(np.int32)
            cv2.fillPoly(cover, [pts], 1, shift=2)
            areas.append(cv2.contourArea(np.asarray(o["points"], np.float32)))
        med = np.median(areas) if areas else 0
        cover = cv2.dilate(cover, np.ones((3, 3), np.uint8))          # ignore 1-px slivers at edges
        unc = (fg & ~cover.astype(bool)).astype(np.uint8)
        n, cc, st, cen = cv2.connectedComponentsWithStats(unc, connectivity=8)
        for k in range(1, n):
            a = st[k, cv2.CC_STAT_AREA]
            if a < 20:
                continue
            w, h = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
            rel = a / med if med else np.nan
            rows.append({"key": key, "kind": kind, "area": a, "rel_area": rel, "w": w, "h": h,
                         "fill": a / (w * h), "x": st[k, 0], "y": st[k, 1]})
            if rel >= 0.4 and len(crops) < 400:
                x, y = st[k, 0], st[k, 1]
                pad = 20
                c = img[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad].copy()
                ov = np.zeros(img.shape[:2], np.uint8)
                for o in objs:
                    cv2.polylines(ov, [np.round(np.asarray(o["points"])).astype(np.int32)], True, 1, 1)
                ovc = ov[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad].astype(bool)
                c[ovc] = (0, 255, 0)
                crops.append((kind, rel, cv2.resize(c, (160, 160))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "uncovered_components.csv"), index=False)
    pd.set_option("display.width", 200)
    for kind, g in df.groupby("kind"):
        print(f"{kind:9s} comps>=20px: {len(g):5d} | rel_area>=0.3: {(g.rel_area >= 0.3).sum():4d} "
              f">=0.5: {(g.rel_area >= 0.5).sum():4d} >=0.8: {(g.rel_area >= 0.8).sum():4d} "
              f"| images with >=0.5: {g[g.rel_area >= 0.5].key.nunique()}")
        print("   rel_area quantiles of comps >= 0.3:",
              np.percentile(g[g.rel_area >= 0.3].rel_area, [10, 50, 90]).round(2) if (g.rel_area >= 0.3).any() else "-")
    for kind in ("IR_color", "EO", "IR_gray"):
        sel = [c for c in crops if c[0] == kind][:48]
        if not sel:
            continue
        rows_img = [np.hstack([c[2] for c in sel[i:i + 8]] + [np.zeros((160, 160, 3), np.uint8)] * (8 - len(sel[i:i + 8])))
                    for i in range(0, len(sel), 8)]
        cv2.imwrite(os.path.join(OUT_DIR, f"montage_{kind}.jpg"), np.vstack(rows_img))


if __name__ == "__main__":
    main()
