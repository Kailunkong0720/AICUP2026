# All-data IR YOLO11l at 640, then IR outlines (x1.02) applied to the big8 candidate
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
& $py train.py IR 60 data=all aug=base imgsz=640 batch=8 model=yolo11l-seg.pt name=IR_all_640L *> train_IR_all_640L.log
& $py geo_apply.py submission_TC_big8_900_eoL.json submission_TC_big8_900_eoL_irL.json run=IR_all_640L imgsz=640 s=1.02 *> geo_irL.log
