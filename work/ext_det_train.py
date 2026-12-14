# -*- coding: utf-8 -*-
"""用外部 Roboflow 熱影像訓練 YOLO 熱點偵測器（ext_yolo_prep.py 產生的資料集）。

初始權重：本機的 yolo11m-seg.pt（COCO 預訓練）的骨幹 / neck 轉到 yolo11m 偵測模型（不另外下載）。
增強：不做色相（hsv_h=0，偽彩色的顏色就是溫度，不能亂改）；上下左右翻轉（空拍沒有固定方向）；
資料本身已經有 Roboflow 的旋轉 / 亮度增強，所以 degrees=0。
每輪的 train / val loss 和 mAP 存在 runs/<name>/results.csv（過擬合檢查用）。
用法：python ext_det_train.py [name=ext_hot_m] [model=yolo11m] [epochs=40] [batch=16] [imgsz=640] [data=yolo_hot | yolo_hot2 | 完整路徑]
"""
import os, sys
import ultralytics.engine.trainer as T
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
T.check_amp = lambda model: True        # 跳過 AMP 檢查（它會去下載 yolo11n.pt）；這張卡之前訓練都用 AMP 沒問題

if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    arch = o.get("model", "yolo11m")
    model = YOLO(arch + ".yaml").load(os.path.join(HERE, arch + "-seg.pt"))
    data = o.get("data", "yolo_hot")
    if not os.path.sep in data and "/" not in data:      # 只給資料夾名（.ps1 不能放中文路徑）
        data = os.path.join(__import__("ext_path").dev(r"D:\太陽面板extradata"), data, "data.yaml")
    model.train(data=data, epochs=int(o.get("epochs", 40)),
                imgsz=int(o.get("imgsz", 640)), batch=int(o.get("batch", 16)), patience=12, seed=0, workers=4,
                hsv_h=0.0, hsv_s=0.3, hsv_v=0.3, fliplr=0.5, flipud=0.5, degrees=0.0, close_mosaic=8,
                project=os.path.join(HERE, "runs"), name=o.get("name", "ext_hot_m"), exist_ok=True, plots=False,
                verbose=False)
