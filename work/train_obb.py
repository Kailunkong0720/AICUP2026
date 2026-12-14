# -*- coding: utf-8 -*-
"""YOLO11 旋轉框（OBB）面板偵測器（11/21；研究：Solar Panel Mapping via Oriented Object Detection、YOLO11-OBB）。
現行流程是「分割遮罩 → 最小外接矩形」，斜拍 / 密集陣列時相鄰面板的遮罩容易黏在一起或切錯；面板本身就是旋轉矩形 → 直接預測旋轉框。
資料：datasets_all/<MOD> 的 4 點多邊形標註（和 OBB 格式相同：類別 + 4 角正規化座標）；非 4 點的（約 0.8%）改用最小外接矩形。
  只用灰階原圖（不含 _c 偽彩色），fold 0 切分和現行 runs/IR 相同 → 可在 fold 0 驗證集上公平比較。
權重：yolo11m-obb.yaml 架構 + 載入 yolo11m-seg.pt 的骨幹 / 頸部（同一個 COCO 預訓練骨幹，不用另外下載 OBB 權重）。
訓練設定照現行 IR 模型（runs/IR/args.yaml）：100 輪、patience 30、batch 16、640、seed 0、deterministic、degrees 0、fliplr 0.5、scale 0.5、hsv_v 0.4。
用法（和現行模型同切分，建議）：python train_obb.py prep104 IR → python train_obb.py train104 IR [name=IR_obb] [degrees=0]
      python train_obb.py prep IR [fold=0]   → datasets_obb/IR（圖片複製、標註轉換、fold 清單）
      python train_obb.py train IR [fold=0] [name=IR_obb_f0] [epochs=100] [degrees=0]
"""
import glob, os, shutil, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = {"IR": dict(imgsz=640, batch=16), "EO": dict(imgsz=1280, batch=2)}
NAMES2 = {"IR": "hotspot", "EO": "crack"}   # 第二類（11/19：EO 是 crack）


def prep(mod, fold):
    src = os.path.join(HERE, "datasets_all", mod)
    dst = os.path.join(HERE, "datasets_obb", mod)
    os.makedirs(os.path.join(dst, "images"), exist_ok=True); os.makedirs(os.path.join(dst, "labels"), exist_ok=True)
    n4 = nfix = 0
    for lab in sorted(glob.glob(os.path.join(src, "labels", "*.txt"))):
        name = os.path.basename(lab)[:-4]
        if name.endswith("_c"):
            continue
        img = os.path.join(src, "images", name + ".jpg")
        if not os.path.exists(img):
            continue
        shutil.copyfile(img, os.path.join(dst, "images", name + ".jpg"))
        out = []
        for line in open(lab):
            v = line.split()
            if len(v) < 7:
                continue
            c, xy = v[0], np.array(v[1:], float).reshape(-1, 2)
            if len(xy) != 4:
                p = cv2.boxPoints(cv2.minAreaRect(xy.astype(np.float32)))
                xy = np.clip(p, 0, 1); nfix += 1
            else:
                n4 += 1
            out.append(c + " " + " ".join("%.6f" % x for x in xy.reshape(-1)))
        open(os.path.join(dst, "labels", name + ".txt"), "w").write("\n".join(out) + "\n")
    for part in ("train", "val"):
        lines = [l.strip() for l in open(os.path.join(src, "fold%d_%s.txt" % (fold, part))) if l.strip() and "_c." not in l]
        open(os.path.join(dst, "fold%d_%s.txt" % (fold, part)), "w").write("\n".join(lines) + "\n")
    open(os.path.join(dst, "fold%d.yaml" % fold), "w", encoding="utf-8").write(
        "path: %s\ntrain: fold%d_train.txt\nval: fold%d_val.txt\nnames:\n  0: solar_panel\n  1: %s\n" % (dst.replace("\\", "/"), fold, fold, NAMES2[mod]))
    print("4 點 %d、改最小外接矩形 %d → %s" % (n4, nfix, dst))


def prep_v104(mod):
    """和現行 runs/IR、runs/EO 相同的切分（datasets/<MOD>/images/train、images/val；val = 104 張留出圖）。"""
    src = os.path.join(HERE, "datasets", mod)
    dst = os.path.join(HERE, "datasets_obb", mod + "_v104")
    n4 = nfix = 0
    for part in ("train", "val"):
        os.makedirs(os.path.join(dst, "images", part), exist_ok=True); os.makedirs(os.path.join(dst, "labels", part), exist_ok=True)
        for img in sorted(glob.glob(os.path.join(src, "images", part, "*.jpg"))):
            name = os.path.basename(img)[:-4]
            shutil.copyfile(img, os.path.join(dst, "images", part, name + ".jpg"))
            lab = os.path.join(src, "labels", part, name + ".txt")
            out = []
            for line in (open(lab) if os.path.exists(lab) else []):
                v = line.split()
                if len(v) < 7:
                    continue
                c, xy = v[0], np.array(v[1:], float).reshape(-1, 2)
                if len(xy) != 4:
                    xy = np.clip(cv2.boxPoints(cv2.minAreaRect(xy.astype(np.float32))), 0, 1); nfix += 1
                else:
                    n4 += 1
                out.append(c + " " + " ".join("%.6f" % x for x in xy.reshape(-1)))
            open(os.path.join(dst, "labels", part, name + ".txt"), "w").write("\n".join(out) + "\n")
    open(os.path.join(dst, "data.yaml"), "w", encoding="utf-8").write(
        "path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n  1: %s\n" % (dst.replace("\\", "/"), NAMES2[mod]))
    print("4 點 %d、改最小外接矩形 %d → %s" % (n4, nfix, dst))


def train(mod, fold, name, epochs, degrees, data=None, imgsz=None, batch=None, size="m", weights=None):
    from ultralytics import YOLO
    # size=l（11/19）：EO 正式分割用 YOLO11l（EO_all_L）→ OBB 也試 l（骨幹載入 yolo11l-seg.pt）
    # weights=（11/25）：直接從完整 OBB 權重開始，例 weights=yolo26m-obb.pt（YOLO26 官方 DOTA 預訓練旋轉框，使用者同意下載）
    model = YOLO(os.path.join(HERE, weights)) if weights else         YOLO("yolo11%s-obb.yaml" % size).load(os.path.join(HERE, "yolo11%s-seg.pt" % size))
    model.train(data=data or os.path.join(HERE, "datasets_obb", mod, "fold%d.yaml" % fold), epochs=epochs, patience=30,
                imgsz=imgsz or CFG[mod]["imgsz"], batch=batch or CFG[mod]["batch"], seed=0, deterministic=True, degrees=degrees,
                fliplr=0.5, flipud=0.0, scale=0.5, hsv_v=0.4, close_mosaic=10, project=os.path.join(HERE, "runs"), name=name,
                exist_ok=True, workers=4, verbose=False)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
    mod = sys.argv[2]; fold = int(o.get("fold", 0))
    if sys.argv[1] == "train" and "data" in o:
        # 11/19：任意切分（例如 data=datasets_obb/IR/g0107.yaml，留出 G01 + G07 驗證斜拍陣列）
        # imgsz= / batch= 覆寫（11/19：密集遠拍小面板用 1024 驗證）
        train(mod, 0, o.get("name", "%s_obb_custom" % mod), int(o.get("epochs", 100)), float(o.get("degrees", 0)),
              data=os.path.join(HERE, o["data"]), imgsz=int(o["imgsz"]) if "imgsz" in o else None,
              batch=int(o["batch"]) if "batch" in o else None, size=o.get("size", "m"), weights=o.get("weights"))
    elif sys.argv[1] == "prep":
        prep(mod, fold)
    elif sys.argv[1] == "prep104":
        prep_v104(mod)
    elif sys.argv[1] == "train104":
        train(mod, 0, o.get("name", "%s_obb" % mod), int(o.get("epochs", 100)), float(o.get("degrees", 0)),
              data=os.path.join(HERE, "datasets_obb", mod + "_v104", "data.yaml"), size=o.get("size", "m"))
    else:
        train(mod, fold, o.get("name", "%s_obb_f%d" % (mod, fold)), int(o.get("epochs", 100)), float(o.get("degrees", 0)))
