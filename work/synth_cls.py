# -*- coding: utf-8 -*-
"""合成熱斑資料增強（data generation）：在正常面板上貼「小亮點」，產生更多小熱斑型的 hotspot 訓練樣本。

動機：測試集彩色 IR 的 hotspot 多半是面板上的小白點（隱裂型），但訓練集的 hotspot 大多是
近拍、大片發熱（G04），分類器看過的小熱斑太少，在遠拍密集場景（G02）表現差。
做法：從訓練集隨機挑正常面板，在拉正後的面板切圖上加一個高斯亮點
      （大小、亮度、位置、橢圓程度都隨機），再用和 hotspot_cls.make_input 相同的方式轉成輸入。
驗證：排除 G02 訓練，在 G02 上用官方評分比較（基準：原分類器 hotspot 0.438）。

用法：
  python synth_cls.py train fold=0 [n_syn=2000]   排除官方 fold 0（G02）訓練 -> runs/hotspot_cls_syn0.pt
  python synth_cls.py train fold=all               全部資料 -> runs/hotspot_cls_synall.pt
"""
import glob, json, os, sys, random
import cv2
import numpy as np
import torch
from hotspot_cls import (load_dataset, fit, read_gray, image_stats, warp_panel, CROP_W, CROP_H)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "9_16_train_set", "train", "IR")


def input_from_crop(crop, med, std):
    """和 hotspot_cls.make_input 相同的三個通道，只是直接吃已拉正的面板切圖。"""
    crop = crop.astype(np.float32)
    z = (crop - med) / std
    local = crop - np.median(crop)
    local = local / (np.abs(local).max() + 1e-3)
    return np.stack([np.clip(z / 3, -3, 3), local, crop / 255.0]).astype(np.float32)


def add_spot(crop, rng):
    """在面板切圖上加一個隨機熱斑，兩種形狀各半：
    - 熱電池片：約一格電池片大小的矩形、邊緣清楚（G02 真實熱斑的樣子：常在面板邊角）
    - 小圓點：較小的高斯亮點（彩色測試圖常見的小白點）"""
    c = crop.astype(np.float32).copy()
    h, w = c.shape
    yy, xx = np.mgrid[0:h, 0:w]
    if rng.rand() < 0.5:
        cw = w / 6 * rng.uniform(0.6, 1.2)          # 面板約 6 x 10 格電池片
        ch = h / 10 * rng.uniform(0.6, 1.4)
        x0 = rng.uniform(0, w - cw)
        y0 = rng.uniform(0, h - ch)
        blob = ((xx >= x0) & (xx < x0 + cw) & (yy >= y0) & (yy < y0 + ch)).astype(np.float32)
        blob = cv2.GaussianBlur(blob, (0, 0), 0.8)
    else:
        cy, cx = rng.uniform(0.04, 0.96) * h, rng.uniform(0.05, 0.95) * w
        sy = rng.uniform(1.0, h / 14)
        sx = sy * rng.uniform(0.7, 1.4)
        blob = np.exp(-(((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2) / 2)
    base = np.median(c)
    top = max(c.max(), base + 20)
    amp = rng.uniform(0.5, 1.1) * (top - base + 20)
    return np.clip(c + amp * blob, 0, 255)


def synth(exclude_ids, n_syn, seed=0):
    rng = np.random.RandomState(seed)
    files = [f for f in sorted(glob.glob(os.path.join(SRC, "label", "*.json")))
             if os.path.splitext(os.path.basename(f))[0] not in exclude_ids]
    rng.shuffle(files)
    out = []
    per_img = max(1, n_syn // max(len(files), 1) + 1)
    for f in files:
        if len(out) >= n_syn:
            break
        shapes = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        neg = [s for s in shapes if s["label"] != "hotspot"]
        if not neg:
            continue
        gray = read_gray(os.path.join(SRC, "image", os.path.basename(f)[:-5] + ".jpg"))
        med, std = image_stats(gray, [s["points"] for s in shapes])
        for j in rng.choice(len(neg), min(per_img, len(neg)), replace=False):
            crop = warp_panel(gray, neg[j]["points"])
            out.append(input_from_crop(add_spot(crop, rng), med, std))
    return np.stack(out[:n_syn])


def train(fold, n_syn=2000):
    X, y, ids = load_dataset()
    if fold == "all":
        val_ids = set()
    else:
        val_ids = set(json.load(open(os.path.join(HERE, "folds.json")))[fold])
    tr = np.array([i not in val_ids for i in ids])
    Xs = synth(val_ids, n_syn)
    print("真實訓練面板 %d（hotspot %d）+ 合成小熱斑 %d" % (tr.sum(), y[tr].sum(), len(Xs)), flush=True)
    Xa = np.concatenate([X[tr], Xs])
    ya = np.concatenate([y[tr], np.ones(len(Xs), int)])
    model = fit(Xa, ya, np.ones(len(ya), bool))
    name = "syn0" if fold == "0" else "syn" + fold
    torch.save(model.state_dict(), os.path.join(HERE, "runs", "hotspot_cls_%s.pt" % name))
    print("saved runs/hotspot_cls_%s.pt" % name)


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "train":
        train(opts.get("fold", "0"), int(opts.get("n_syn", 2000)))
