# YOLO26-seg vs YOLO11-seg for the IR panel model on official fold 0 (30 epochs; curves show plateau ~15-25).
# Waits until the LoRA jobs are done. ASCII-only comments (PowerShell 5.1 + UTF-8 without BOM).
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "vlm_lora|vlm_hotspot" }) { Start-Sleep 30 }

& $py train.py IR 30 fold=0 aug=base model=yolo26m-seg.pt name=IR_of0_y26 *> train_IR_of0_y26.log
& $py eval_official.py fold=0 mods=IR IR=IR_of0_y26 cls=of0 out=preds_of0_y26.json hotspot=0.02,0.05 *> eval_y26.log
