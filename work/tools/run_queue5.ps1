# 11/19 night: after queue4, EO OBB with the large backbone (YOLO11l-OBB, 1280, 942 / 104 split, 40 epochs) -> runs/EO_obbL.
# EO OBB (m) was +0.0015 solar on the leaderboard; the production EO seg model is L. ASCII-only.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
while (-not (Test-Path eop_d_done.txt)) { Start-Sleep -Seconds 60 }
$py = "..\.venv\Scripts\python"
& $py -u train_obb.py train104 EO name=EO_obbL epochs=40 size=l *> train_EO_obbL.log
"EO OBB L DONE" | Out-File eo_obbL_done.txt
