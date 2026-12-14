# Night queue 6: EO YOLO11l-seg on all data, then replace EO panel set in the main candidate
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_night3c|run_night5" }) { Start-Sleep 60 }

& $py train.py EO 40 data=all aug=base imgsz=1280 batch=2 model=yolo11l-seg.pt name=EO_all_L *> train_EO_all_L.log
& $py geo_eo.py set submission_TC_ivlB_900_geo.json submission_TC_ivlB_900_geoEO.json run=EO_all_L *> geo_eo_set.log
