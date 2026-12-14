# 11/19: tilted-array check. Seg (current recipe) and OBB detectors trained on the same split: train = all IR except G01 + G07,
# held-out = G01 + G07 (346 images, 33 tilted). ASCII-only.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
& $py -u train.py IR 100 data=g0107 name=IR_g0107_seg *> train_IR_g0107_seg.log
& $py -u train_obb.py train IR data=datasets_obb\IR\g0107.yaml name=IR_g0107_obb *> train_IR_g0107_obb.log
"G0107 DONE" | Out-File g0107_done.txt
