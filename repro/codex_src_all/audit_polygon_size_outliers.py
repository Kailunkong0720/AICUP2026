"""Structural-error audit on the current best submission: polygons whose area is far from the image's
median module area (possible merged modules ~2x, split modules ~0.5x), per image type, and how much
of the outlier polygon lies on foreground.  Writes a montage of the largest outliers per type."""
import json, os, sys
import numpy as np
import cv2
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fg_refine import foreground

SRC = __import__("codex_paths").AICUP
BEST = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "submission_pv_a0257_top17_fg_eo0.5_irc0.5_irdorig_colorig.json")
OUT = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "structural_audit")


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def is_color(im):
    sm = im[::4, ::4].astype(int)
    return np.abs(sm[..., 0] - sm[..., 1]).mean() + np.abs(sm[..., 1] - sm[..., 2]).mean() > 6


def main():
    os.makedirs(OUT, exist_ok=True)
    sub = json.load(open(BEST, encoding="utf-8"))
    rows, crops = [], {}
    for key, objs in sub.items():
        mod = key.split("/")[1]
        img = imread(os.path.join(SRC, "9_30_test_set", key.replace("/", os.sep)))
        if mod == "EO":
            kind = "EO"
        elif is_color(img):
            kind = "IR_color"
        else:
            kind = "IR_gray"
        if len(objs) < 4:
            continue
        areas = np.array([cv2.contourArea(np.asarray(o["points"], np.float32)) for o in objs])
        med = np.median(areas)
        for k, (o, a) in enumerate(zip(objs, areas)):
            rel = a / med
            rows.append({"key": key, "kind": kind, "idx": k, "label": o["label"], "rel_area": rel, "n_img": len(objs)})
            if (rel >= 1.7 or rel <= 0.55) and len(crops.setdefault(kind, [])) < 64:
                pts = np.asarray(o["points"], np.float32)
                x0, y0 = np.floor(pts.min(0)).astype(int) - 8
                x1, y1 = np.ceil(pts.max(0)).astype(int) + 8
                x0, y0 = max(x0, 0), max(y0, 0)
                c = img[y0:y1, x0:x1].copy()
                cv2.polylines(c, [np.round(pts - [x0, y0]).astype(np.int32)], True, (0, 255, 0), 1)
                cv2.putText(c, f"{rel:.1f}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                crops[kind].append(cv2.resize(c, (128, 128)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "polygon_size_outliers.csv"), index=False)
    for kind, g in df.groupby("kind"):
        print(f"{kind:9s} n={len(g):6d}  rel>=1.7: {(g.rel_area >= 1.7).sum():4d}  rel>=2.5: {(g.rel_area >= 2.5).sum():4d}  "
              f"rel<=0.55: {(g.rel_area <= 0.55).sum():4d}  rel<=0.35: {(g.rel_area <= 0.35).sum():4d}  "
              f"| hotspots among rel>=1.7: {((g.rel_area >= 1.7) & (g.label == 'hotspot')).sum()}")
    for kind, cs in crops.items():
        rows_img = [np.hstack(cs[i:i + 8] + [np.zeros((128, 128, 3), np.uint8)] * (8 - len(cs[i:i + 8])))
                    for i in range(0, len(cs), 8)]
        cv2.imwrite(os.path.join(OUT, f"outliers_{kind}.jpg"), np.vstack(rows_img))


if __name__ == "__main__":
    main()
