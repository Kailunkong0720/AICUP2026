# 11/19: EO unseen-scene check. Seg and OBB (both YOLO11m, 1280, 40 epochs, seed 0) on the same split:
# train = all EO except G01 + G07, held-out = G01 + G07. ASCII-only.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
& $py -u train.py EO 40 data=g0107 name=EO_g0107_seg model=yolo11m-seg.pt *> train_EO_g0107_seg.log
& $py -u train_obb.py train EO data=datasets_obb\EO\g0107.yaml name=EO_g0107_obb epochs=40 *> train_EO_g0107_obb.log
"EO G0107 DONE" | Out-File eo_g0107_done.txt
