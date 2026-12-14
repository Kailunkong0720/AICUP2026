# EO fold 1 (G04, 310 cracks): YOLO11m vs YOLO11l, compare crack and panel TIoU
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
& $py train.py EO 40 fold=1 aug=base imgsz=1280 batch=2 name=EO_of1_M *> train_EO_of1_M.log
& $py train.py EO 40 fold=1 aug=base imgsz=1280 batch=2 model=yolo11l-seg.pt name=EO_of1_L *> train_EO_of1_L.log
& $py crack_eval.py 1 EO_of1_M EO_of1_L *> crack_eval_f1.log
