"""Does the black background of IR images coincide with the outside of the GT panel polygons?

For every training IR image: foreground = pixels brighter than a small threshold; GT = union of all
labeled polygons (solar_panel + hotspot).  Reports per-group IoU(foreground, GT union), the share of
GT area that is dark, and the share of foreground outside GT.  Read-only on the source data.
"""
import csv, glob, json, os
import numpy as np
import cv2
import pandas as pd

SRC = __import__("codex_paths").AICUP
IMG = os.path.join(SRC, r"9_16_train_set\train\IR\image")
LAB = os.path.join(SRC, r"9_16_train_set\train\IR\label")
OUT = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "ir_foreground_vs_gt_audit.csv")


def imread_gray(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)


def main():
    with open(os.path.join(SRC, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8") as f:
        group = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    rows = []
    for jp in sorted(glob.glob(os.path.join(LAB, "*.json"))):
        fid = os.path.splitext(os.path.basename(jp))[0]
        im = imread_gray(os.path.join(IMG, fid + ".jpg"))
        lab = json.load(open(jp, encoding="utf-8"))
        gt = np.zeros(im.shape, np.uint8)
        n = 0
        for s in lab["shapes"]:
            pts = np.array(s["points"], np.float32)
            if len(pts) == 2:
                (x0, y0), (x1, y1) = pts
                pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
            cv2.fillPoly(gt, [np.round(pts).astype(np.int32)], 1)
            n += 1
        g = gt.astype(bool)
        row = {"frame_id": fid, "group": group.get(fid, "?"), "n_poly": n, "gt_frac": g.mean()}
        for thr in (8, 20, 40):
            fg = im > thr
            inter, union = (fg & g).sum(), (fg | g).sum()
            row[f"iou_t{thr}"] = inter / union if union else np.nan
            row[f"gt_dark_t{thr}"] = 1 - (fg & g).sum() / max(g.sum(), 1)
            row[f"fg_outside_t{thr}"] = (fg & ~g).sum() / max(fg.sum(), 1)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    print(df.groupby("group")[["n_poly", "gt_frac", "iou_t8", "iou_t20", "gt_dark_t20", "fg_outside_t20"]]
          .median().round(3).to_string())
    print("\nall images: median IoU t8/t20/t40 =", df[["iou_t8", "iou_t20", "iou_t40"]].median().round(3).tolist())


if __name__ == "__main__":
    main()
