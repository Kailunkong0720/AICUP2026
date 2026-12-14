# Night queue 7: retry IR 1024 mask_ratio=2 with batch 2 (batch 4 hit CUDA OOM at epoch 7)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_night3c|run_night5|run_night6" }) { Start-Sleep 60 }

& $py train.py IR 60 fold=0 aug=base imgsz=1024 batch=2 mask_ratio=2 name=IR_of0_1024_mr2b *> train_IR_of0_1024_mr2b.log
& $py geo_exp2.py cache IR_of0_1024_mr2b 1024 flips=n *> geo_cache_mr2b.log
