# -*- coding: utf-8 -*-
"""把 LabelMe JSON 轉成 YOLO-seg 格式，EO / IR 各自一個資料集，切 90/10 train/val。"""
import json, os, random, shutil, glob

import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "9_16_train_set", "train")
OUT = os.path.join(ROOT, "work", "datasets")
CLASSES = {"EO": ["solar_panel", "crack"], "IR": ["solar_panel", "hotspot"]}
VAL_FRAC = 0.1
SEED = 0


def split_ids():
    ids = sorted(os.path.splitext(os.path.basename(p))[0]
                 for p in glob.glob(os.path.join(SRC, "EO", "label", "*.json")))
    # 依「是否含異常」分層切，讓 val 裡異常比例和 train 接近
    def has_anom(i):
        for mod in ("EO", "IR"):
            d = json.load(open(os.path.join(SRC, mod, "label", i + ".json"), encoding="utf-8"))
            if any(s["label"] != "solar_panel" for s in d["shapes"]):
                return True
        return False
    rnd = random.Random(SEED)
    pos = [i for i in ids if has_anom(i)]
    neg = [i for i in ids if i not in set(pos)]
    val = set()
    for group in (pos, neg):
        g = group[:]
        rnd.shuffle(g)
        val.update(g[:round(len(g) * VAL_FRAC)])
    return [i for i in ids if i not in val], sorted(val)


def convert(mod, train_ids, val_ids):
    names = CLASSES[mod]
    base = os.path.join(OUT, mod)
    for split, ids in (("train", train_ids), ("val", val_ids)):
        img_dir = os.path.join(base, "images", split)
        lbl_dir = os.path.join(base, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        for i in ids:
            d = json.load(open(os.path.join(SRC, mod, "label", i + ".json"), encoding="utf-8"))
            w, h = d["imageWidth"], d["imageHeight"]
            lines = []
            for s in d["shapes"]:
                pts = s["points"]
                if len(pts) < 3:
                    continue
                coords = []
                for x, y in pts:
                    coords += [min(max(x / w, 0), 1), min(max(y / h, 0), 1)]
                lines.append(" ".join([str(names.index(s["label"]))] + ["%.6f" % c for c in coords]))
            with open(os.path.join(lbl_dir, i + ".txt"), "w") as f:
                f.write("\n".join(lines))
            dst = os.path.join(img_dir, i + ".jpg")
            if not os.path.exists(dst):
                shutil.copy(os.path.join(SRC, mod, "image", i + ".jpg"), dst)
    with open(os.path.join(base, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("path: %s\ntrain: images/train\nval: images/val\nnames:\n" % base.replace("\\", "/"))
        for k, n in enumerate(names):
            f.write("  %d: %s\n" % (k, n))


if __name__ == "__main__":
    tr, va = split_ids()
    print("train %d / val %d" % (len(tr), len(va)))
    with open(os.path.join(ROOT, "work", "val_ids.txt"), "w") as f:
        f.write("\n".join(va))
    for mod in ("EO", "IR"):
        convert(mod, tr, va)
        print(mod, "done")
