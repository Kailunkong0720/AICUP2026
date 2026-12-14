# -*- coding: utf-8 -*-
"""面板多邊形化簡方式的比較（官方 TIoU，fold 0 驗證集，只看幾何、不看類別）。

YOLO 給的是遮罩輪廓，要化簡成多邊形送出。官方 TIoU 約等於 IoU 的平方，所以外框貼不貼合
會同時影響 solar_panel、hotspot、crack。這裡把所有面板（不分類別）和 GT（solar_panel + 異常都算面板）比。
方法：
  dp02（目前）：凸包 + approxPolyDP(0.02×周長)；dp01 / dp04：不同化簡程度
  quad：自動找剛好 4 個頂點的 approxPolyDP；rect：最小外接矩形
  hull：凸包原樣（最多 100 點）
  再加上以重心為中心縮放 0.98～1.04 倍（檢查 YOLO 遮罩有沒有系統性偏大或偏小）
用法：python poly_exp.py IR|EO
"""
import json, os, sys
import cv2
import numpy as np
from ultralytics import YOLO
import official_metric as M
from infer import image_list, IMGSZ
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = {"IR": "IR_of0", "EO": "EO_of0"}


def simplify(xy, method):
    xy = np.asarray(xy, np.float32)
    if len(xy) < 3:
        return None
    hull = cv2.convexHull(xy)
    peri = cv2.arcLength(hull, True)
    if method.startswith("dp"):
        p = cv2.approxPolyDP(hull, float(method[2:]) / 100 * peri, True).reshape(-1, 2)
    elif method == "quad":
        p = None
        for e in np.linspace(0.005, 0.1, 40):
            q = cv2.approxPolyDP(hull, e * peri, True).reshape(-1, 2)
            if len(q) <= 4:
                p = q
                break
    elif method == "rect":
        p = cv2.boxPoints(cv2.minAreaRect(xy))
    else:
        p = hull.reshape(-1, 2)
        if len(p) > 100:
            p = p[:: int(np.ceil(len(p) / 100))]
    if p is None or len(p) < 4:
        p = cv2.boxPoints(cv2.minAreaRect(xy))
    return p.astype(np.float64)


def scale(p, s):
    c = p.mean(0)
    return c + (p - c) * s


def main(mod):
    fold = "0"
    model = YOLO(os.path.join(HERE, "runs", RUN[mod], "weights", "best.pt"))
    ids = json.load(open(os.path.join(HERE, "folds.json")))[fold]
    gt0 = M.load_train_gt(ids, (mod,))
    gt = {k: [{"label": "solar_panel", "points": o["points"]} for o in v] for k, v in gt0.items()}
    masks = {}
    for i, path in image_list("val", mod, fold):
        key = "train/%s/image/%s.jpg" % (mod, i)
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if mod == "IR":
            img = normalize_ir(img)
        r = model.predict(img, imgsz=IMGSZ[mod], conf=0.05, iou=0.6, max_det=300, retina_masks=True, verbose=False)[0]
        masks[key] = [xy for xy, c in zip(r.masks.xy, r.boxes.conf.tolist()) if c >= 0.65] if r.masks is not None else []
    print("%s fold %s：%d 張圖" % (mod, fold, len(masks)), flush=True)
    for method in ("dp02", "dp01", "dp04", "quad", "rect", "hull"):
        row = []
        for s in (0.98, 1.0, 1.02, 1.04):
            pred = {}
            for k, xs in masks.items():
                pred[k] = []
                for xy in xs:
                    p = simplify(xy, method)
                    if p is not None:
                        pred[k].append({"label": "solar_panel", "points": scale(p, s).tolist()})
            row.append(M.f1_tiou(pred, gt)[1]["solar_panel"])
        print("%-5s  縮放 0.98 %.4f | 1.00 %.4f | 1.02 %.4f | 1.04 %.4f" % ((method,) + tuple(row)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
