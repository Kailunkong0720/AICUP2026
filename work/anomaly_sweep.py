# -*- coding: utf-8 -*-
"""kNN 逐張圖異常偵測的變化比較（G02，官方評分，送 N 個 hotspot）。

特徵來源：cls（微調過的 ConvNeXt 倒數第二層，目前用的）、imnet（ImageNet 預訓練、未微調的 ConvNeXt）、
         pix（面板 z 值圖縮到 16x24 直接當特徵）
距離：k = 3 / 5 / 10 的 kNN，以及到同圖中位特徵的距離（centroid）
用法：python anomaly_sweep.py [cls=of0_cnx]
"""
import json, os, sys
import cv2
import numpy as np
import torch
import torchvision
import hotspot_cls as H
import official_metric as M
from anomaly import image_crops, embed, knn_scores
from eval_cls import panels as fold0_panels
from reclassify_hotspot import image_path
from val_mix import select
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__))


def imnet_model():
    m = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    return m.cuda().eval()


def main(cls_name):
    d = fold0_panels()
    keys = [k for k, v in d.items() if v]
    cls_m = H.load_classifier(cls_name)
    imn = imnet_model()
    per = {}   # key -> dict(feature name -> F), plus z, X
    for k in keys:
        gray = H.read_gray(image_path(k))
        z, X = image_crops(gray, d[k])
        pix = np.stack([cv2.resize(c, (16, 24), interpolation=cv2.INTER_AREA).ravel() for c in z])
        pix = pix - pix.mean(1, keepdims=True)
        pix = pix / (np.linalg.norm(pix, axis=1, keepdims=True) + 1e-6)
        per[k] = {"cls": embed(cls_m, X), "imnet": embed(imn, X), "pix": pix, "X": X}
    items = [o for k in keys for o in d[k]]
    cls_p = H.predict(cls_m, np.concatenate([per[k]["X"] for k in keys]))
    gt = M.load_train_gt(json.load(open(os.path.join(HERE, "folds.json")))["0"], ("IR",))
    cls_r = pct_rank(cls_p)

    def report(name, s, with_cls=False):
        r = pct_rank(s)
        if with_cls:
            r = (r + cls_r) / 2
        for o, x in zip(items, r):
            o["_s"] = float(x)
        res = [M.f1_tiou(select(d, "_s", n), gt)[1]["hotspot"] for n in (200, 250, 300)]
        print("%-26s N=200 %.4f  N=250 %.4f  N=300 %.4f" % ((name,) + tuple(res)), flush=True)

    report("classifier", cls_p)
    for feat in ("cls", "imnet", "pix"):
        for mode, k in (("knn", 3), ("knn", 5), ("knn", 10), ("centroid", 0)):
            s = np.concatenate([knn_scores(per[kk][feat], k=max(k, 1), mode=mode) for kk in keys])
            tag = "%s-%s%s" % (feat, mode, k if mode == "knn" else "")
            report(tag, s)
            report(tag + " +cls", s, with_cls=True)


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[1:])
    main(opts.get("cls", "of0_cnx"))
