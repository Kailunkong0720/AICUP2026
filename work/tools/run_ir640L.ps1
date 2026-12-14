# IR at native 640 with YOLO11l (EO-L transferred to the LB; IR 1024 did not) - fold 0 geometry check
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
& $py train.py IR 60 fold=0 aug=base imgsz=640 batch=8 model=yolo11l-seg.pt name=IR_of0_640L *> train_IR_of0_640L.log
& $py geo_exp2.py cache IR_of0_640L 640 flips=n *> geo_cache_640L.log
& $py geo_exp2.py cache IR_of0_640L@last 640 flips=n *>> geo_cache_640L.log
& $py geo_exp2.py cache IR_of0@last 640 flips=n *>> geo_cache_640L.log
