"""(1) Are adjacent GT panels separated by dark gaps (one foreground component per panel)?
(2) Is the EO background masked the same way?

For each training image (IR and EO): foreground connected components (area >= 20 px) vs number of
GT polygons, the share of GT polygons whose best component has IoU >= 0.9 with them, and the
foreground-vs-GT-union IoU for EO.  Read-only on the source data.
"""
import csv, glob, json, os
import numpy as np
import cv2
import pandas as pd

SRC = __import__("codex_paths").AICUP
OUT = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "foreground_component_audit.csv")


def imread_gray(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)


def poly_mask(shape, pts):
    m = np.zeros(shape, np.uint8)
    pts = np.array(pts, np.float32)
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def main():
    with open(os.path.join(SRC, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8") as f:
        group = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    rows = []
    for mod in ("IR", "EO"):
        labs = sorted(glob.glob(os.path.join(SRC, rf"9_16_train_set\train\{mod}\label\*.json")))
        for jp in labs[::3]:                                   # every third image is enough for an audit
            fid = os.path.splitext(os.path.basename(jp))[0]
            im = imread_gray(os.path.join(SRC, rf"9_16_train_set\train\{mod}\image", fid + ".jpg"))
            shapes = json.load(open(jp, encoding="utf-8"))["shapes"]
            fg = (im > 20).astype(np.uint8)
            n_cc, cc = cv2.connectedComponents(fg, connectivity=4)
            areas = np.bincount(cc.ravel())
            big = [k for k in range(1, n_cc) if areas[k] >= 20]
            union = np.zeros(im.shape, bool)
            good = 0
            for s in shapes:
                m = poly_mask(im.shape, s["points"])
                union |= m
                lab_in = cc[m]
                lab_in = lab_in[lab_in > 0]
                if lab_in.size == 0:
                    continue
                k = np.bincount(lab_in).argmax()
                comp = cc == k
                iou = (comp & m).sum() / (comp | m).sum()
                good += iou >= 0.9
            fgb = fg.astype(bool)
            rows.append({"mod": mod, "frame_id": fid, "group": group.get(fid, "?"), "n_poly": len(shapes),
                         "n_comp": len(big), "share_poly_own_comp": good / max(len(shapes), 1),
                         "fg_gt_iou": (fgb & union).sum() / max((fgb | union).sum(), 1)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    print(df.groupby(["mod", "group"])[["n_poly", "n_comp", "share_poly_own_comp", "fg_gt_iou"]].median().round(3).to_string())
    print(df.groupby("mod")[["share_poly_own_comp", "fg_gt_iou"]].median().round(3))


if __name__ == "__main__":
    main()
