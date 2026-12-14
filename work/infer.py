# -*- coding: utf-8 -*-
"""用訓練好的模型推論，輸出帶 confidence 的原始預測（之後再調門檻）。

用法：python infer.py val|test [fold=K] [EO=<run名>] [IR=<run名>] [out=<檔名>] [mods=EO,IR] [src=gray|color]
  src=color：驗證時 IR 改用假彩色版（color_val/IR），測模型在偽彩色圖上的表現
  imgsz_IR=N / imgsz_EO=N：推論解析度（要和該模型訓練時的 imgsz 一致）
  val + fold=K：推論 GroupKFold 第 K 折的驗證圖（沒看過的場景）
  val 不給 fold：推論舊的隨機切分 val_ids.txt
  EO / IR：runs/ 底下的資料夾名，預設 EO、IR
輸出：preds_<split>.json（或 out 指定）  { "<key>": [{"label","points","conf"}, ...] }
"""
import glob, json, os, sys
import cv2
import numpy as np
from ultralytics import YOLO
from ir_color import normalize_ir

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMGSZ = {"EO": 1280, "IR": 640}
NAMES = {"EO": ["solar_panel", "crack"], "IR": ["solar_panel", "hotspot"]}


# 多邊形化簡方式（poly_exp.py 在 fold 0 用官方 TIoU 比較的結果）：
#   IR：最小外接矩形、放大 1.02 倍 0.8965（原本 dp02 0.855）；EO：凸包原樣 0.924（原本 0.900）
POLY = {"IR": ("rect", 1.02), "EO": ("hull", 1.0)}


def to_polygon_v2(xy, mod):
    """依 POLY 的設定把遮罩輪廓轉成多邊形（v2；舊版 to_polygon 保留做對照）。"""
    xy = np.asarray(xy, dtype=np.float32)
    if len(xy) < 3:
        return None
    method, s = POLY[mod]
    hull = cv2.convexHull(xy).reshape(-1, 2)
    if method == "rect":
        p = cv2.boxPoints(cv2.minAreaRect(xy))
    else:
        p = hull if len(hull) <= 100 else hull[:: int(np.ceil(len(hull) / 100))]
    if len(p) < 3:
        p = cv2.boxPoints(cv2.minAreaRect(xy))
    c = p.mean(0)
    p = c + (p - c) * s
    return [[round(float(x), 1), round(float(y), 1)] for x, y in p]


def to_polygon(xy):
    """把 mask 輪廓化簡成少量頂點的多邊形（面板大多是四邊形）。"""
    xy = np.asarray(xy, dtype=np.float32)
    if len(xy) < 3:
        return None
    hull = cv2.convexHull(xy)
    peri = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.02 * peri, True).reshape(-1, 2)
    if len(approx) < 4:
        approx = cv2.boxPoints(cv2.minAreaRect(xy))
    if len(approx) > 100:
        approx = hull.reshape(-1, 2)[:: int(np.ceil(len(hull) / 100))]
    return [[round(float(x), 1), round(float(y), 1)] for x, y in approx]


def val_image_path(i, mod, src="gray"):
    """src=color 時 IR 改讀 make_color_ir.py 產生的假彩色驗證圖。"""
    if src == "color" and mod == "IR":
        return os.path.join(HERE, "color_val", "IR", i + ".jpg")
    return os.path.join(ROOT, "9_16_train_set", "train", mod, "image", i + ".jpg")


def image_list(split, mod, fold=None, src="gray"):
    if split == "val":
        if fold is not None:
            ids = json.load(open(os.path.join(HERE, "folds.json")))[str(fold)]
        else:
            ids = open(os.path.join(HERE, "val_ids.txt")).read().split()
        return [(i, val_image_path(i, mod, src)) for i in ids]
    files = sorted(glob.glob(os.path.join(ROOT, "9_30_test_set", "test", mod, "image", "*.jpg")))
    return [(os.path.splitext(os.path.basename(p))[0], p) for p in files]


def main(split, fold=None, runs=None, out_name=None, mods=("EO", "IR"), src="gray", imgsz=None):
    runs = runs or {"EO": "EO", "IR": "IR"}
    imgsz = dict(IMGSZ, **(imgsz or {}))
    out = {}
    for mod in mods:
        model = YOLO(os.path.join(HERE, "runs", runs[mod], "weights", "best.pt"))
        for i, path in image_list(split, mod, fold, src):
            key = "%s/%s/image/%s.jpg" % ("train" if split == "val" else "test", mod, i)
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if mod == "IR":
                img = normalize_ir(img)  # 偽彩色 IR -> 灰階
            r = model.predict(img, imgsz=imgsz[mod], conf=0.05, iou=0.6,
                              max_det=300, retina_masks=True, verbose=False)[0]
            objs = []
            if r.masks is not None:
                for xy, c, k in zip(r.masks.xy, r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    poly = to_polygon(xy)
                    if poly:
                        # points 維持舊化簡方式（下游的分數都以它對應），points_v2 是新的多邊形（最後送出時替換）
                        objs.append({"label": NAMES[mod][int(k)], "points": poly, "conf": round(c, 4),
                                     "points_v2": to_polygon_v2(xy, mod)})
            out[key] = objs
        print(mod, "done", len(out))
    out_name = out_name or "preds_%s.json" % split
    with open(os.path.join(HERE, out_name), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("wrote", out_name)


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1], opts.get("fold"),
         {"EO": opts.get("EO", "EO"), "IR": opts.get("IR", "IR")}, opts.get("out"),
         tuple(opts.get("mods", "EO,IR").split(",")), opts.get("src", "gray"),
         {m: int(opts["imgsz_" + m]) for m in ("EO", "IR") if "imgsz_" + m in opts})
