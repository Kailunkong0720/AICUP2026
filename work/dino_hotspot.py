# -*- coding: utf-8 -*-
"""DINOv2 特徵 + 邏輯迴歸判斷 hotspot（第三個判斷者，給 ensemble 用）。

DINOv2 是自監督的視覺基礎模型，特徵對換場景、換色調比較穩健。
每片面板切圖（偽彩色先轉灰階）-> DINOv2-base 的 CLS + 平均 patch 特徵 -> 邏輯迴歸。

用法：
  python dino_hotspot.py val                    官方分組 fold 0 / fold 1 上的 AUC（訓練時排除該折）
  python dino_hotspot.py test [src=...] [pseudo=1]
      用全部訓練面板（pseudo=1 時再加上 VLM 的彩色 pseudo-label）訓練，替彩色測試面板加 dino 欄位
"""
import glob, json, os, sys
import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_DIR = os.path.join(ROOT, "models", "dinov2-base")   # 用 curl 下載（huggingface_hub 會卡住）
TRAIN_IR = os.path.join(ROOT, "9_16_train_set", "train", "IR")
PAD = 0.1
POS, NEG, NEG_RATIO = 0.9, 0.05, 15


def read(path):
    return normalize_ir(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR))


def crop(img, poly):
    pts = np.asarray(poly, np.float32)
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    w, h = x1 - x0, y1 - y0
    X0, Y0 = int(max(0, x0 - PAD * w)), int(max(0, y0 - PAD * h))
    X1, Y1 = int(min(img.shape[1], x1 + PAD * w)) + 1, int(min(img.shape[0], y1 + PAD * h)) + 1
    c = img[Y0:Y1, X0:X1]
    return cv2.cvtColor(cv2.resize(c, (224, 224), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)


class Dino:
    def __init__(self):
        self.proc = AutoImageProcessor.from_pretrained(MODEL_DIR)
        self.model = AutoModel.from_pretrained(MODEL_DIR, dtype=torch.float16).cuda().eval()

    @torch.no_grad()
    def feats(self, crops, bs=128):
        out = []
        for b in range(0, len(crops), bs):
            inp = self.proc(images=crops[b:b + bs], return_tensors="pt", do_resize=False, do_center_crop=False)
            h = self.model(pixel_values=inp["pixel_values"].cuda().half()).last_hidden_state.float()
            f = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
            out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
        return np.concatenate(out)


def train_feats(dino):
    cache = os.path.join(HERE, "dino_train_feats.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["F"], z["y"], z["ids"]
    crops, y, ids = [], [], []
    for f in sorted(glob.glob(os.path.join(TRAIN_IR, "label", "*.json"))):
        i = os.path.splitext(os.path.basename(f))[0]
        img = read(os.path.join(TRAIN_IR, "image", i + ".jpg"))
        for s in json.load(open(f, encoding="utf-8"))["shapes"]:
            if len(s["points"]) >= 3:
                crops.append(crop(img, s["points"])); y.append(int(s["label"] == "hotspot")); ids.append(i)
    F = dino.feats(crops)
    y, ids = np.array(y), np.array(ids)
    np.savez_compressed(cache, F=F, y=y, ids=ids)
    return F, y, ids


def fit_lr(F, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(F)
    lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000).fit(sc.transform(F), y)
    return lambda G: lr.predict_proba(sc.transform(G))[:, 1]


def run_val():
    from hotspot_cls import auc
    F, y, ids = train_feats(Dino())
    folds = json.load(open(os.path.join(HERE, "folds.json")))
    for k in ("0", "1"):
        va = np.isin(ids, folds[k])
        p = fit_lr(F[~va], y[~va])(F[va])
        best = max(((2 * ((p >= t) & (y[va] == 1)).sum() / max((p >= t).sum() + y[va].sum(), 1)), t)
                   for t in np.arange(0.05, 1, 0.05))
        print("DINOv2 fold %s：%d 片（hotspot %d）AUC %.4f，最佳 F1 %.3f @ %.2f"
              % (k, va.sum(), y[va].sum(), auc(y[va], p), best[0], best[1]), flush=True)


def run_test(src, pseudo):
    dino = Dino()
    F, y, _ = train_feats(dino)
    d = json.load(open(os.path.join(HERE, src), encoding="utf-8"))
    items = [(k, j) for k, v in d.items() for j, o in enumerate(v) if o.get("color")]
    crops, last, img = [], None, None
    for k, j in items:
        if k != last:
            img, last = read(os.path.join(ROOT, "9_30_test_set", *k.split("/"))), k
        crops.append(crop(img, d[k][j]["points"]))
    Ft = dino.feats(crops)
    if pseudo:
        vlm = np.array([d[k][j]["vlm"] for k, j in items])
        pi = np.where(vlm >= POS)[0]
        ni = np.where(vlm < NEG)[0]
        ni = np.random.RandomState(0).choice(ni, min(len(ni), NEG_RATIO * len(pi)), replace=False)
        F = np.concatenate([F, Ft[pi], Ft[ni]])
        y = np.concatenate([y, np.ones(len(pi), int), np.zeros(len(ni), int)])
        print("加入彩色 pseudo-label：正 %d、負 %d" % (len(pi), len(ni)), flush=True)
    p = fit_lr(F, y)(Ft)
    for (k, j), v in zip(items, p):
        d[k][j]["dino"] = round(float(v), 4)
    out = src.replace(".json", "_d.json")
    json.dump(d, open(os.path.join(HERE, out), "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote", out)


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    if sys.argv[1] == "val":
        run_val()
    else:
        run_test(opts.get("src", "preds_test_v2_2stage_vlm_c.json"), opts.get("pseudo", "1") == "1")
