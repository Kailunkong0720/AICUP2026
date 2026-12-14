# -*- coding: utf-8 -*-
"""[fork-2] PV-HSD 局部熱點偵測器 YOLO11l（原偽彩 RGB 輸入）—— f3 的集成夥伴（12/01，主線指派的備案；TP-YOLO 在留出組明顯落後後改做）。
設定同 Codex 基線 work/pvhsd_hotspot_model/run_experiment.py（YOLO11m：mAP50 .75872 / mAP50-95 .33005 / recall .71335），只換：
  骨幹 YOLO11l（yolo11l.yaml + 本機 yolo11l-seg.pt COCO 權重）、batch 4（16 GB 顯存；Ultralytics nbs 64 梯度累積 → 有效 batch 同 64）。
同 group 切分（D:\\AICUP_ext\\PV-HSD-2025\\data\\group_data.yaml：sha256(seed:prefix) mod 5）、imgsz 1024、100 輪、patience 18、seed 27112026、同 aug。
用法：python fork2_yolo11l.py
"""
import pathlib
from multiprocessing import freeze_support

ROOT = pathlib.Path(__import__("ext_path").dev(r"D:\AICUP_ext\PV-HSD-2025"))
WEIGHTS = pathlib.Path(__file__).resolve().parent / "yolo11l-seg.pt"


def train():
    from ultralytics import YOLO
    model = YOLO("yolo11l.yaml").load(str(WEIGHTS))
    model.train(
        data=str(ROOT / "data" / "group_data.yaml"), epochs=100, patience=18,
        imgsz=1024, batch=4, device=0, workers=4, seed=27112026,
        deterministic=True, project=str(ROOT / "runs"), name="fork2_pvhsd_yolo11l_1024_group20_aug1",
        exist_ok=True, verbose=False, close_mosaic=0,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.18,
        fliplr=0.5, flipud=0.5, degrees=0.0, translate=0.05,
        scale=0.25, mosaic=0.0, mixup=0.0, copy_paste=0.0,
        plots=True,
    )


if __name__ == "__main__":
    freeze_support()
    train()
