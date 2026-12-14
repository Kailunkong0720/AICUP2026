# -*- coding: utf-8 -*-
"""在官方 fold 0（G02，訓練時排除）上快速比較多個 hotspot 分類器，以及它們的平均（ensemble）。

流程和測試集相同：fold 0 的 IR 面板預測（preds_of0_ir640.json）-> merge_panels -> 分類器評分，
再取分數最高的前 N 片當 hotspot，用官方評分算 hotspot TIoU（基準：ResNet18 0.438、ConvNeXt 0.536，N=250）。
切圖只算一次（依各模型的切圖大小快取）。
用法：python eval_cls.py of0 of0_cnx of0_cnx_s1 ...   [ens=of0_cnx,of0_cnx_s1,...]（多組用 ; 分隔）
"""
import json, os, sys
import numpy as np
import torch
import official_metric as M
import hotspot_cls as H
from reclassify_hotspot import merge_panels, PANEL_CONF, image_path
from val_mix import select
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__))
NS = (200, 250, 300)


def panels():
    raw = json.load(open(os.path.join(HERE, "preds_of0_ir640.json"), encoding="utf-8"))
    d = {}
    for k, objs in raw.items():
        if "/IR/" in k:
            d[k] = merge_panels([o for o in objs if o["conf"] >= PANEL_CONF])
    return d


_CROPS = {}


def crops(d, size):
    if size not in _CROPS:
        H.set_crop(*size)
        X = []
        for k, v in d.items():
            if not v:
                continue
            gray = H.read_gray(image_path(k))
            med, std = H.image_stats(gray, [o["points"] for o in v])
            X += [H.make_input(gray, o["points"], med, std) for o in v]
        _CROPS[size] = np.stack(X)
    return _CROPS[size]


def score(d, name):
    m = H.load_classifier(name)
    p = H.predict(m, crops(d, H.crop_of(name)))
    del m
    torch.cuda.empty_cache()
    return p


def metric(d, gt, s):
    items = [o for v in d.values() for o in v]
    for o, x in zip(items, s):
        o["_s"] = float(x)
    return [M.f1_tiou(select(d, "_s", n), gt)[1].get("hotspot", 0) for n in NS]


def main(names, ens):
    d = panels()
    gt = M.load_train_gt(json.load(open(os.path.join(HERE, "folds.json")))["0"], ("IR",))
    scores = {}
    print("%-28s" % "classifier" + "".join("  N=%d" % n for n in NS))
    for n in names:
        scores[n] = score(d, n)
        print("%-28s" % n + "".join("  %.4f" % v for v in metric(d, gt, scores[n])), flush=True)
    for group in ens:
        mix = np.mean([pct_rank(scores[g]) for g in group], 0)
        print("%-28s" % ("ENS(" + "+".join(group) + ")")[:28] + "".join("  %.4f" % v for v in metric(d, gt, mix)), flush=True)


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if "=" not in a]
    ens = []
    for a in sys.argv[1:]:
        if a.startswith("ens="):
            ens = [g.split(",") for g in a[4:].split(";")]
    main(names, ens)
