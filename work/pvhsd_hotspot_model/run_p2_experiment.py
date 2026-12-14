# -*- coding: utf-8 -*-
"""Single-change YOLO11m P2-head ablation on the fixed PV-HSD group split."""
from pathlib import Path
from multiprocessing import freeze_support
from ultralytics import YOLO

ROOT = Path((lambda q: (__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), __import__("ext_path").dev(q))[1])(r"D:\AICUP_ext\PV-HSD-2025"))
DATA = ROOT / "data" / "group_data.yaml"
WEIGHTS = Path(__file__).resolve().parents[1] / "yolo11m-seg.pt"
MODEL = Path(__file__).with_name("yolo11m_p2.yaml")
RUN_NAME = "pvhsd_local_hotspot_yolo11m_p2_1024_group20_aug1_retry"

def main():
    if not DATA.exists():
        raise FileNotFoundError(DATA)
    if not WEIGHTS.exists():
        raise FileNotFoundError(WEIGHTS)
    model = YOLO(str(MODEL)).load(str(WEIGHTS))
    model.train(
        data=str(DATA), epochs=100, patience=18, imgsz=1024, batch=4, nbs=64,
        device=0, workers=4, seed=27112026, deterministic=True,
        project=str(ROOT / "runs"), name=RUN_NAME, exist_ok=True, verbose=False,
        close_mosaic=0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.18,
        fliplr=0.5, flipud=0.5, degrees=0.0, translate=0.05,
        scale=0.25, mosaic=0.0, mixup=0.0, copy_paste=0.0, plots=True,
    )


if __name__ == "__main__":
    freeze_support()
    main()
