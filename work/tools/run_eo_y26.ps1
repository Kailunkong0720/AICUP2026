# EO fold 0: YOLO26-l seg vs YOLO11-l seg (same recipe: 1280, batch 2, 40 epochs), then own-set TIoU
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
& $py train.py EO 40 fold=0 aug=base imgsz=1280 batch=2 model=yolo26l-seg.pt name=EO_of0_y26L *> train_EO_of0_y26L.log
& $py geo_eo.py val main=EO_of0_L aux=EO_of0_y26L *> geo_eo_y26.log
