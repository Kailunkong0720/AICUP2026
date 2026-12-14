# -*- coding: utf-8 -*-
"""遮罩轉多邊形第 2 輪：加入 approxPolyN（OpenCV 5，用最少面積增加把凸包擬合成剛好 N 邊形）。

EO 面板有透視變形（不是矩形），目前用凸包原樣 0.924；IR 用最小外接矩形。
這裡比較 hull / rect / quad4（approxPolyN 4 邊）/ poly6 / poly8，以及縮放倍數，可指定不同模型。
用法：python poly_exp2.py EO|IR <run> <imgsz> [fold=0]
"""
import json, os, sys
import cv2
import numpy as np
from ultralytics import YOLO
import official_metric as M
from infer import image_list
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))


def simplify(xy, method):
    xy = np.asarray(xy, np.float32)
    if len(xy) < 3:
        return None
    hull = cv2.convexHull(xy)
    if method == "rect":
        p = cv2.boxPoints(cv2.minAreaRect(xy))
    elif method.startswith("n"):
        try:
            p = cv2.approxPolyN(hull, int(method[1:]), ensure_convex=True).reshape(-1, 2)
        except cv2.error:
            p = cv2.boxPoints(cv2.minAreaRect(xy))
    else:
        p = hull.reshape(-1, 2)
        if len(p) > 100:
            p = p[:: int(np.ceil(len(p) / 100))]
    if len(p) < 3:
        p = cv2.boxPoints(cv2.minAreaRect(xy))
    return p.astype(np.float64)


def scale(p, s):
    c = p.mean(0)
    return c + (p - c) * s


def main(mod, run, imgsz, fold="0"):
    model = YOLO(os.path.join(HERE, "runs", run, "weights", "best.pt"))
    ids = json.load(open(os.path.join(HERE, "folds.json")))[fold]
    gt0 = M.load_train_gt(ids, (mod,))
    gt = {k: [{"label": "solar_panel", "points": o["points"]} for o in v] for k, v in gt0.items()}
    masks = {}
    for i, path in image_list("val", mod, fold):
        key = "train/%s/image/%s.jpg" % (mod, i)
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if mod == "IR":
            img = normalize_ir(img)
        r = model.predict(img, imgsz=imgsz, conf=0.05, iou=0.6, max_det=300, retina_masks=True, verbose=False)[0]
        masks[key] = [xy for xy, c in zip(r.masks.xy, r.boxes.conf.tolist()) if c >= 0.65] if r.masks is not None else []
    print("%s %s @%d fold %s：%d 張圖" % (mod, run, imgsz, fold, len(masks)), flush=True)
    for method in ("hull", "rect", "n4", "n5", "n6", "n8"):
        row = []
        for s in (0.99, 1.0, 1.01, 1.02):
            pred = {}
            for k, xs in masks.items():
                pred[k] = []
                for xy in xs:
                    p = simplify(xy, method)
                    if p is not None:
                        pred[k].append({"label": "solar_panel", "points": scale(p, s).tolist()})
            row.append(M.f1_tiou(pred, gt)[1]["solar_panel"])
        print("%-5s  ×0.99 %.4f | ×1.00 %.4f | ×1.01 %.4f | ×1.02 %.4f" % ((method,) + tuple(row)), flush=True)


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[4:])
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), opts.get("fold", "0"))
