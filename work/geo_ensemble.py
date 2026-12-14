# -*- coding: utf-8 -*-
"""面板外框的幾何 ensemble：多個 YOLO 模型對同一片面板的外框取平均（WBF 的概念用在遮罩上）。

主模型（640）的每片面板，找輔助模型（1024 等）中 IoU 最高、且 >= MATCH_IOU 的同一片面板，
兩者都轉成最小外接矩形後，把 4 個角點對齊（依角度排序）再平均；找不到對應就保留主模型的外框。
在 fold 0（G02 等，訓練時排除）上用官方 TIoU 比較（不分類別，只看外框）。
用法：python geo_ensemble.py val    （比較 640 單獨 / 1024 單獨 / 兩者平均，各種放大倍數）
"""
import json, os, sys
import cv2
import numpy as np
from shapely.geometry import Polygon
from ultralytics import YOLO
import official_metric as M
from infer import image_list
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))
MATCH_IOU = 0.5


def rect(xy):
    return cv2.boxPoints(cv2.minAreaRect(np.asarray(xy, np.float32))).astype(np.float64)


def order(p):
    c = p.mean(0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return p


def align_avg(a, b):
    """兩個四邊形的角點對齊後平均（試 4 種起點，取角點距離最小的對齊方式）。"""
    a, b = order(a), order(b)
    best = min((np.roll(b, s, 0) for s in range(4)), key=lambda q: np.abs(q - a).sum())
    return (a + best) / 2


def iou(p, q):
    P, Q = Polygon(p), Polygon(q)
    if not P.is_valid or not Q.is_valid:
        return 0
    i = P.intersection(Q).area
    return i / (P.area + Q.area - i + 1e-9)


def scale(p, s):
    c = p.mean(0)
    return c + (p - c) * s


def predict_rects(run, imgsz, keys_paths):
    model = YOLO(os.path.join(HERE, "runs", run, "weights", "best.pt"))
    out = {}
    for key, path in keys_paths:
        img = normalize_ir(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR))
        r = model.predict(img, imgsz=imgsz, conf=0.05, iou=0.6, max_det=300, retina_masks=True, verbose=False)[0]
        out[key] = [rect(xy) for xy, c in zip(r.masks.xy, r.boxes.conf.tolist()) if c >= 0.65 and len(xy) >= 3] \
            if r.masks is not None else []
    return out


def fuse(main, aux):
    res = {}
    for k, ps in main.items():
        fused = []
        for p in ps:
            cand = [(iou(p, q), q) for q in aux.get(k, [])]
            v, q = max(cand, key=lambda t: t[0]) if cand else (0, None)
            fused.append(align_avg(p, q) if v >= MATCH_IOU else p)
        res[k] = fused
    return res


def run_val():
    ids = json.load(open(os.path.join(HERE, "folds.json")))["0"]
    kp = [("train/IR/image/%s.jpg" % i, p) for i, p in image_list("val", "IR", "0")]
    gt0 = M.load_train_gt(ids, ("IR",))
    gt = {k: [{"label": "solar_panel", "points": o["points"]} for o in v] for k, v in gt0.items()}
    a = predict_rects("IR_of0", 640, kp)
    b = predict_rects("IR_of0_1024", 1024, kp)
    f = fuse(a, b)
    for name, R in (("640", a), ("1024", b), ("640+1024 平均", f)):
        row = []
        for s in (1.0, 1.01, 1.02, 1.03):
            pred = {k: [{"label": "solar_panel", "points": scale(p, s).tolist()} for p in v] for k, v in R.items()}
            row.append(M.f1_tiou(pred, gt)[1]["solar_panel"])
        print("%-16s ×1.00 %.4f | ×1.01 %.4f | ×1.02 %.4f | ×1.03 %.4f" % ((name,) + tuple(row)), flush=True)


if __name__ == "__main__":
    run_val()
