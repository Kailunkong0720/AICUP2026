"""Per acquisition group: best IR/EO pad on the held-out val images (clip, nearest overlap)."""
import csv, os, pickle, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom_fg_refine_val import poly_v2, THR, SRC, CACHE, load_gt, imread
from fg_refine import refine_image
from tiou_metric import f1_single_class

raw = pickle.load(open(CACHE, "rb"))
with open(os.path.join(SRC, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8") as f:
    group = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
ids = open(os.path.join(SRC, "work", "val_ids.txt")).read().split()
pads = [None, 0.25, 0.5, 0.75, 1.0, 1.25]
for mod in ("IR", "EO"):
    imgs = {i: imread(os.path.join(SRC, "9_16_train_set", "train", mod, "image", i + ".jpg")) for i in ids}
    base = {}
    for i in ids:
        objs = [o for o in raw[(mod, i)] if o["conf"] >= THR[o["label"]]]
        base[i] = [p for p in (poly_v2(o["xy"], mod) for o in objs) if p]
    preds = {None: base}
    for pad in pads[1:]:
        preds[pad] = {i: [p for p in refine_image(imgs[i], base[i], None, thr=20, mode="clip", overlap="nearest", pad=pad)
                          if p is not None] for i in ids}
    gt = {i: load_gt(mod, i) for i in ids}
    for g in sorted({group[i] for i in ids}):
        sel = [i for i in ids if group[i] == g]
        n_gt = sum(len(gt[i]) for i in sel)
        f = [f1_single_class({i: preds[p][i] for i in sel}, {i: gt[i] for i in sel})[0] for p in pads]
        best = pads[1 + int(np.argmax(f[1:]))]
        print(f"{mod} {g} imgs={len(sel):3d} gt={n_gt:5d} base={f[0]:.3f} "
              + " ".join(f"p{p}={v:.3f}" for p, v in zip(pads[1:], f[1:])) + f"  best={best}", flush=True)
