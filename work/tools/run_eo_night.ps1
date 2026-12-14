# EO geometry experiments (fold 0): polygon methods, yolo11l-seg EO, IR quad check
# waits for run_geo_night.ps1 to finish first
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_geo_night" }) { Start-Sleep 60 }

& $py poly_exp2.py EO EO_of0 1280 *> poly2_EO_of0.log
& $py poly_exp2.py IR IR_of0_1024 1024 *> poly2_IR_of0_1024.log

& $py train.py EO 40 fold=0 aug=base imgsz=1280 batch=2 model=yolo11l-seg.pt name=EO_of0_L *> train_EO_of0_L.log
& $py poly_exp2.py EO EO_of0_L 1280 *> poly2_EO_of0_L.log
