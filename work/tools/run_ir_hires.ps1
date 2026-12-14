# fold 0 的 IR 解析度比較：640（基準）/ 1024 / 1280，每個都用官方評分算分
# 用法：powershell -ExecutionPolicy Bypass -File work\tools\run_ir_hires.ps1
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
$thr = "hotspot=0.02,0.05,0.1,0.3,0.5"

# 等 fold 0 的 EO 訓練結束
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "train.py EO" }) { Start-Sleep 30 }

& $py eval_official.py fold=0 mods=IR IR=IR_of0 cls=of0 out=preds_of0_ir640.json $thr *> eval_ir640.log

& $py train.py IR 60 fold=0 aug=base imgsz=1024 batch=6 name=IR_of0_1024 *> train_IR_of0_1024.log
& $py eval_official.py fold=0 mods=IR IR=IR_of0_1024 cls=of0 imgsz_IR=1024 out=preds_of0_ir1024.json $thr *> eval_ir1024.log

& $py train.py IR 60 fold=0 aug=base imgsz=1280 batch=4 name=IR_of0_1280 *> train_IR_of0_1280.log
& $py eval_official.py fold=0 mods=IR IR=IR_of0_1280 cls=of0 imgsz_IR=1280 out=preds_of0_ir1280.json $thr *> eval_ir1280.log
