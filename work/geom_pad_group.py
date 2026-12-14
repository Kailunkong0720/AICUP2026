# -*- coding: utf-8 -*-
"""依場地掃 IR 留邊（10/27）：遠拍密集 G02（= 灰階密集測試圖的代理，只在 Private 評分）要用多少留邊？
驗證同 geom_fg_refine_val（104 張 val_ids、正式模型沒看過、官方 TIoU）。
用法：python geom_pad_group.py
"""
import csv, os, pickle, sys
import numpy as np
sys.path.insert(0, __import__("ext_path").ext("codex_src", r"D:\codextaiyang\src"))
from fg_refine import refine_image
from tiou_metric import f1_single_class
from geom_fg_refine_val import poly_v2, load_gt, imread, THR, SRC

CACHE = __import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl")


def main():
    raw = pickle.load(open(CACHE, "rb"))
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(SRC, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    items = {i: [p for p in (poly_v2(o["xy"], "IR") for o in objs if o["conf"] >= THR[o["label"]]) if p is not None]
             for (m, i), objs in raw.items() if m == "IR"}
    imgs = {i: imread(os.path.join(SRC, "9_16_train_set", "train", "IR", "image", i + ".jpg")) for i in items}
    gt = {i: load_gt("IR", i) for i in items}
    sets = {"G02": [i for i in items if grp.get(i) == "G02"], "近拍其他": [i for i in items if grp.get(i) != "G02"]}
    print({k: len(v) for k, v in sets.items()})
    for pad in (-1, 0.5, 0.75, 1.0, 1.25, 1.5):
        pred = {i: items[i] if pad < 0 else [p for p in refine_image(imgs[i], items[i], None, mode="clip", thr=20, pad=pad, overlap="nearest") if p is not None] for i in items}
        row = []
        for name, ids in sets.items():
            f1 = f1_single_class({i: pred[i] for i in ids}, {i: gt[i] for i in ids})[0]
            row.append("%s %.4f" % (name, f1))
        print("留邊 %s：%s" % ("不動" if pad < 0 else pad, "  ".join(row)), flush=True)


if __name__ == "__main__":
    main()
