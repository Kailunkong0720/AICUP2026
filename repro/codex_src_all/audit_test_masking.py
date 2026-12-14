"""Does the test set follow the same "black outside the modules" masking as the training set?

For the current best submission (test) and for baseline YOLO predictions on the held-out val images
(train), report per image type:
  poly_on_fg   = share of predicted-polygon area lying on foreground pixels
  fg_covered   = share of foreground pixels covered by some predicted polygon
  black_frac   = share of the image that is background
If the test statistics look like the validation ones, the masking convention transfers.
"""
import json, os, pickle, sys
import numpy as np
import cv2
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fg_refine import foreground
from geom_fg_refine_val import poly_v2, THR, imread, SRC, CACHE

SUB = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "submission_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json")


def stats(img, polys, thr=20):
    fg = foreground(img, thr)
    cover = np.zeros(fg.shape, np.uint8)
    on, tot = 0, 0
    for p in polys:
        m = np.zeros(fg.shape, np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(p, np.float32) * 4).astype(np.int32)], 1, shift=2)
        m = m.astype(bool)
        on += (m & fg).sum()
        tot += m.sum()
        cover |= m
    return on / max(tot, 1), (fg & cover.astype(bool)).sum() / max(fg.sum(), 1), 1 - fg.mean()


def is_color(im):
    sm = im[::4, ::4].astype(int)
    return np.abs(sm[..., 0] - sm[..., 1]).mean() + np.abs(sm[..., 1] - sm[..., 2]).mean() > 6


def main():
    rows = []
    sub = json.load(open(SUB, encoding="utf-8"))
    for key, objs in sub.items():
        mod = key.split("/")[1]
        img = imread(os.path.join(SRC, "9_30_test_set", key.replace("/", os.sep)))
        kind = mod + ("_color" if mod == "IR" and is_color(img) else "")
        a, b, c = stats(img, [o["points"] for o in objs])
        rows.append({"split": "test", "kind": kind, "poly_on_fg": a, "fg_covered": b, "black_frac": c})
    raw = pickle.load(open(CACHE, "rb"))
    for (mod, i), objs in raw.items():
        img = imread(os.path.join(SRC, "9_16_train_set", "train", mod, "image", i + ".jpg"))
        polys = [poly_v2(o["xy"], mod) for o in objs if o["conf"] >= THR[o["label"]]]
        a, b, c = stats(img, [p for p in polys if p])
        rows.append({"split": "val", "kind": mod, "poly_on_fg": a, "fg_covered": b, "black_frac": c})
    df = pd.DataFrame(rows)
    df.to_csv(__import__("os").path.join(__import__("codex_paths").CODEX, "results", "test_masking_audit.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df.groupby(["split", "kind"])[["poly_on_fg", "fg_covered", "black_frac"]]
          .agg(["median", "mean"]).round(3).to_string())
    print(df.groupby(["split", "kind"]).size())


if __name__ == "__main__":
    main()
