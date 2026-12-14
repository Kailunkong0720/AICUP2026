# Geometry experiments (fold 0): flip TTA caches, resume 1280, train yolo11l-seg 1024
# usage: powershell -ExecutionPolicy Bypass -File work\tools\run_geo_night.ps1
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"

& $py geo_exp2.py cache IR_of0 640 flips=n,h,v *> geo_cache_640.log
& $py geo_exp2.py cache IR_of0_1024 1024 flips=n,h,v *> geo_cache_1024.log

& $py train.py IR resume name=IR_of0_1280 *> train_IR_of0_1280_resume.log
& $py geo_exp2.py cache IR_of0_1280 1280 flips=n,h,v *> geo_cache_1280.log

& $py train.py IR 60 fold=0 aug=base imgsz=1024 batch=4 model=yolo11l-seg.pt name=IR_of0_1024L *> train_IR_of0_1024L.log
& $py geo_exp2.py cache IR_of0_1024L 1024 flips=n,h,v *> geo_cache_1024L.log
