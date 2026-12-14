# EO fold 0 with YOLO11x-seg (L beat M on EO and transferred to the LB); same recipe as EO_of0_L
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
& $py train.py EO 40 fold=0 aug=base imgsz=1280 batch=2 model=yolo11x-seg.pt name=EO_of0_X *> train_EO_of0_X.log
& $py geo_eo.py val main=EO_of0_L aux=EO_of0_X *> geo_eo_x.log
