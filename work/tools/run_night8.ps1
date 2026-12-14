# Night queue 8: full IR 1280 run with batch 3 (batch 4 hit OOM at epoch 43), then geometry cache
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_night6|run_night7" }) { Start-Sleep 60 }

& $py train.py IR 60 fold=0 aug=base imgsz=1280 batch=3 name=IR_of0_1280b *> train_IR_of0_1280b.log
& $py geo_exp2.py cache IR_of0_1280b 1280 flips=n *> geo_cache_1280b.log
& $py geo_exp2.py cache IR_of0_1280b@last 1280 flips=n *>> geo_cache_1280b.log
