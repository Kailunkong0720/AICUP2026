# -*- coding: utf-8 -*-
"""在模擬彩色資料（sim_color.py → datasets_color/IR）上微調 IR YOLO11m-seg（10/29，彩色新框架）。
起點 = 灰階 IR 模型 runs/IR（同類別 solar_panel / hotspot）；驗證 = fold 0（不參與訓練，只看過擬合曲線）。
增強：色相 / 飽和度調小（保住調色盤的冷熱對應）、縮放 0.6（近拍訓練圖也模擬遠拍小面板）、旋轉 180、上下左右翻轉。
用法：python train_sim_color.py [epochs=40] [name=IRc_sim] [data=data.yaml]
"""
import os, sys
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))


def main(epochs, name, data):
    model = YOLO(os.path.join(HERE, "runs", "IR", "weights", "best.pt"))
    model.train(data=os.path.join(HERE, "datasets_color", "IR", data), epochs=epochs, imgsz=640, batch=16,
                project=os.path.join(HERE, "runs"), name=name, exist_ok=False, seed=0, deterministic=True,
                close_mosaic=10, patience=15, degrees=180, flipud=0.5, fliplr=0.5, scale=0.6,
                hsv_h=0.005, hsv_s=0.2, hsv_v=0.3, workers=4, verbose=False, plots=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("epochs", 40)), o.get("name", "IRc_sim"), o.get("data", "data.yaml"))
