# -*- coding: utf-8 -*-
"""EO 面板分割：提高訓練解析度（10/20 發現 EO 1920×1080 縮到 1280 時漏抓約 14% 的小面板）。
設定和 EO_f0_strong（fold 0 驗證用的 m 模型）完全相同，只把 imgsz 1280 → 1600，比較 fold 0 的 solar_panel TIoU。
用法：python eo_hr_train.py [name=EO_f0_1600] [imgsz=1600] [model=yolo11m-seg.pt] [data=fold0|all] [epochs=40] [batch=2]
"""
import os, sys
import ultralytics.engine.trainer as T
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
T.check_amp = lambda model: True

if __name__ == "__main__":
    import torch
    # Windows 顯存超用時會溢出到系統記憶體、速度掉好幾倍（10/21 batch 2 @1600 要 20.5 GB）→ 限制 90%，超過直接報錯
    torch.cuda.set_per_process_memory_fraction(0.9)
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    data = os.path.join(HERE, "datasets_all", "EO", o.get("data", "fold0") + ".yaml")
    m = o.get("model", "yolo11m-seg.pt")
    YOLO(os.path.join(HERE, m) if os.path.exists(os.path.join(HERE, m)) else m).train(
        data=data, imgsz=int(o.get("imgsz", 1600)), batch=int(o.get("batch", 2)), epochs=int(o.get("epochs", 40)),
        patience=30, workers=4, close_mosaic=10, overlap_mask=True, mask_ratio=4,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.5, degrees=180, translate=0.1, scale=0.6, flipud=0.5, fliplr=0.5, mosaic=1.0,
        project=os.path.join(HERE, "runs"), name=o.get("name", "EO_f0_1600"), exist_ok=True, plots=False, verbose=False)
