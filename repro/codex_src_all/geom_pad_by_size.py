"""Choose the IR pad per image from its median panel size (far/dense G02-like vs close-up).

Val: pooled IR F1 for constant pads and for the rule  pad = big_pad if median panel short side < T else small_pad.
Test: distribution of the median panel short side for grey and colour IR images of the base submission.
"""
import json, os, pickle, sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom_fg_refine_val import poly_v2, THR, SRC, CACHE, load_gt, imread
from fg_refine import refine_image
from tiou_metric import f1_single_class

BASE = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "submission_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json")


def short_side(polys):
    s = [min(cv2.minAreaRect(np.asarray(p, np.float32))[1]) for p in polys if len(p) >= 3]
    return float(np.median(s)) if s else 0.0


def is_color(im):
    sm = im[::4, ::4].astype(int)
    return np.abs(sm[..., 0] - sm[..., 1]).mean() + np.abs(sm[..., 1] - sm[..., 2]).mean() > 6


raw = pickle.load(open(CACHE, "rb"))
ids = open(os.path.join(SRC, "work", "val_ids.txt")).read().split()
imgs = {i: imread(os.path.join(SRC, "9_16_train_set", "train", "IR", "image", i + ".jpg")) for i in ids}
base = {}
for i in ids:
    objs = [o for o in raw[("IR", i)] if o["conf"] >= THR[o["label"]]]
    base[i] = [p for p in (poly_v2(o["xy"], "IR") for o in objs) if p]
gt = {i: load_gt("IR", i) for i in ids}
size = {i: short_side(base[i]) for i in ids}
cache = {}
for pad in (0.5, 0.75, 1.0):
    cache[pad] = {i: [p for p in refine_image(imgs[i], base[i], None, thr=20, mode="clip", overlap="nearest", pad=pad)
                      if p is not None] for i in ids}
print("val median short side quantiles:", np.percentile(list(size.values()), [10, 25, 50, 75, 90]).round(1))
for pad in (0.5, 0.75, 1.0):
    print(f"constant pad {pad}: F1 {f1_single_class(cache[pad], gt)[0]:.4f}")
for T in (30, 40, 50, 60, 80):
    for big in (0.75, 1.0):
        pred = {i: cache[big if size[i] < T else 0.5][i] for i in ids}
        n_big = sum(size[i] < T for i in ids)
        print(f"rule T={T} big={big}: F1 {f1_single_class(pred, gt)[0]:.4f}  ({n_big} val images use big pad)")
sub = json.load(open(BASE, encoding="utf-8"))
test = {"gray": [], "color": []}
for key, objs in sub.items():
    if "/IR/" not in key:
        continue
    im = imread(os.path.join(SRC, "9_30_test_set", key.replace("/", os.sep)))
    test["color" if is_color(im) else "gray"].append(short_side([o["points"] for o in objs]))
for k, v in test.items():
    v = np.array(v)
    print(f"test {k}: n={len(v)} median short side quantiles {np.percentile(v[v > 0], [10, 25, 50, 75, 90]).round(1)} "
          f"| share < 30/40/50/60 px: {[(v[v > 0] < t).mean().round(2) for t in (30, 40, 50, 60)]}")
