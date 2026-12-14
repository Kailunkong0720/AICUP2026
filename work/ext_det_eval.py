# -*- coding: utf-8 -*-
"""外部資料訓練的熱點偵測器 → 我們自己的 GT 面板上驗證（偵測器沒看過任何比賽資料，全部 1046 張訓練 IR 都能當驗證）。

影像用 color_val/IR（訓練集灰階 IR 用測試集調色盤轉成的偽彩色），面板用 GT 外框；
面板分數 = 中心點落在面板內的 hot 框的最高信心值（沒有 = 0）。
和 gray_val.py 同樣的三場景（fold 0 = G02 遠拍、1 = G04 近拍、2 = G01/G03…）算 AUC / AP / 最佳 F1，
並和「分類器（各 fold 用沒看過該 fold 的模型）」比較、看兩者排名平均有沒有互補。
用法：python ext_det_eval.py run=<runs/ 下的偵測器資料夾> [cls=sw_lr1aug_s0+sw_lr1aug_s1] [imgsz=640] [w=best|last] [tiles=0|2|3]
"""
import json, os, sys
import cv2
import numpy as np
from ultralytics import YOLO
import hotspot_cls as H
import gray_val as G
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "9_16_train_set", "train", "IR", "label")


AUG = os.environ.get("EXT_TTA") == "1"      # YOLO 測試時增強（翻轉 + 多尺度；thermofuse notebook：mAP50-95 +0.017）


def detect(model, img, imgsz=640, tiles=0, conf=0.01):
    """整張圖偵測；tiles=N 時另外把圖切成 N×N 塊（重疊 25%），每塊放大到 imgsz 再偵測，框座標換回原圖
    （SAHI 式切塊推論：遠拍的小熱點在整張圖縮放時會消失）。回傳中心點 xy、信心值、類別。"""
    outs = []
    H, W = img.shape[:2]
    views = [(0, 0, img)]
    if tiles:
        th, tw = int(np.ceil(H / tiles * 1.25)), int(np.ceil(W / tiles * 1.25))
        for y0 in np.linspace(0, H - th, tiles).astype(int):
            for x0 in np.linspace(0, W - tw, tiles).astype(int):
                views.append((x0, y0, img[y0:y0 + th, x0:x0 + tw]))
    for x0, y0, v in views:
        b = model.predict(v, imgsz=imgsz, conf=conf, iou=0.5, max_det=300, augment=AUG, verbose=False)[0].boxes
        if len(b):
            xy = b.xywh[:, :2].cpu().numpy() + [x0, y0]
            outs.append((xy, b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)))
    if not outs:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0, int)
    return tuple(np.concatenate(z) for z in zip(*outs))


def det_scores(run, imgsz=640, w="best", tiles=0):
    """依 hotspot_cls.load_dataset 的順序（label 檔排序、點數 ≥3 的 shape）回傳每片 GT 面板的偵測分數 [hot, other]。
    w：best / last（訓練中途可用 last 先試）；tiles：切塊推論；結果快取在 ext_det_<run>_<w>[_i<imgsz>][_t<tiles>].npy。"""
    tag = w + ("_i%d" % imgsz if imgsz != 640 else "") + ("_t%d" % tiles if tiles else "") + ("_tta" if AUG else "")
    cache = os.path.join(HERE, "ext_det_%s_%s.npy" % (run, tag))
    if os.path.exists(cache):
        return np.load(cache)
    model = YOLO(os.path.join(HERE, "runs", run, "weights", w + ".pt"))
    out = []
    for f in sorted(os.listdir(SRC)):
        i = os.path.splitext(f)[0]
        shapes = [s for s in json.load(open(os.path.join(SRC, f), encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        img = cv2.imdecode(np.fromfile(os.path.join(HERE, "color_val", "IR", i + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
        xy, cf, cl = detect(model, img, imgsz, tiles)
        for s in shapes:
            poly = np.asarray(s["points"], np.float32)
            sc = [0.0, 0.0]
            for (x, y), c, k in zip(xy, cf, cl):
                if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
                    sc[k] = max(sc[k], float(c))
            out.append(sc)
    out = np.array(out, np.float32)
    np.save(cache, out)
    return out


def report(name, y, s, ids, folds):
    for k in G.FOLDS:
        m = np.isin(ids, folds[k])
        if y[m].sum() == 0:
            continue
        yk, sk = y[m], s[m]
        o = np.argsort(-sk); prec = np.cumsum(yk[o]) / np.arange(1, len(o) + 1)
        ap = float((prec * yk[o]).sum() / yk.sum())
        print("%-30s fold %s  AUC %.4f  AP %.4f  F1 %.3f  F1(每圖≤1) %.3f" % (
            name[:30], k, H.auc(yk, sk), ap, G.best_f1(yk, sk)[0], G.best_f1(yk, G.capped(sk, ids[m], 1))[0]), flush=True)


def main(run, cls_tags, imgsz, w="best", tiles=0):
    X, y, ids = H.load_dataset()
    folds = json.load(open(os.path.join(HERE, "folds.json")))
    d = det_scores(run, imgsz, w, tiles)
    assert len(d) == len(y), (len(d), len(y))
    print("GT 面板 %d（hotspot %d）；偵測到 hot 的面板 %d" % (len(y), y.sum(), (d[:, 0] > 0).sum()))
    report("det hot", y, d[:, 0], ids, folds)
    report("det hot+other", y, np.maximum(d[:, 0], d[:, 1]), ids, folds)
    if cls_tags:
        c = np.zeros(len(y))
        for k in G.FOLDS:
            m = np.isin(ids, folds[k])
            s = G.scores(cls_tags, k, X, m)
            if s is None:
                print("缺分類器模型", cls_tags, k)
                return
            c[m] = s
        report("分類器 " + "+".join(cls_tags), y, c, ids, folds)
        for w in (0.15, 0.3):
            # 每個 fold 內排名後混合（和測試集選法一樣是排名加權）
            mix = np.zeros(len(y))
            for k in G.FOLDS:
                m = np.isin(ids, folds[k])
                mix[m] = (1 - w) * pct_rank(c[m]) + w * pct_rank(d[m, 0])
            report("分類器 + det 排名（w %.2f）" % w, y, mix, ids, folds)
        from select_color import tie_rank
        for w in (0.1, 0.15, 0.25):
            # 測試集實際用的方式：排名加權，偵測器欄位同分取平均名次（select_color.py 的 "det~"）
            mix = np.zeros(len(y))
            for k in G.FOLDS:
                m = np.isin(ids, folds[k])
                mix[m] = (1 - w) * pct_rank(c[m]) + w * tie_rank(d[m, 0])
            report("分類器 + det 同分平均排名（w %.2f）" % w, y, mix, ids, folds)
        for w in (0.05, 0.1, 0.2, 0.4):
            # 只加分：分類器排名 + w × 偵測器原始信心值（沒偵測到 = 0 → 不加分，不會有大量同分的排名雜訊）
            mix = np.zeros(len(y))
            for k in G.FOLDS:
                m = np.isin(ids, folds[k])
                mix[m] = pct_rank(c[m]) + w * d[m, 0]
            report("分類器 + det 加分（w %.2f）" % w, y, mix, ids, folds)


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[1:])
    tags = opts.get("cls", "sw_lr1aug_s0+sw_lr1aug_s1")
    main(opts["run"], tags.split("+") if tags else [], int(opts.get("imgsz", 640)), opts.get("w", "best"),
         int(opts.get("tiles", 0)))
