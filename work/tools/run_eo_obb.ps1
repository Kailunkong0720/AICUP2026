# 11/19: production EO OBB detector (same 942 / 104 split as runs/EO, YOLO11m-OBB, 1280, 40 epochs, seed 0).
# Only used for tilted EO test images if the G01+G07 unseen-scene check favours OBB. ASCII-only.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
& $py -u train_obb.py train104 EO name=EO_obb epochs=40 *> train_EO_obb.log
"EO OBB DONE" | Out-File eo_obb_done.txt
