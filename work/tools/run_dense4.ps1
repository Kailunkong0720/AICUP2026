# 11/19: dense-site unseen check (hold out G06 + G08 + G09 + G12 = 52 dense IR images). Waits for the EO queue first.
# Seg 640 (current recipe), seg 1024, OBB 640, OBB 1024; then the formal-pipeline evaluation. ASCII-only.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
while (-not (Test-Path eo_g0107_done.txt)) { Start-Sleep -Seconds 60 }
$py = "..\.venv\Scripts\python"
& $py -u eo_g0107_eval.py *> eo_g0107_eval.log
& $py -u train.py IR 100 data=dense4 name=IR_dense4_seg *> train_IR_dense4_seg.log
& $py -u train_obb.py train IR data=datasets_obb\IR\dense4.yaml name=IR_dense4_obb *> train_IR_dense4_obb.log
& $py -u train.py IR 100 data=dense4 name=IR_dense4_seg1024 imgsz=1024 batch=8 *> train_IR_dense4_seg1024.log
& $py -u train_obb.py train IR data=datasets_obb\IR\dense4.yaml name=IR_dense4_obb1024 imgsz=1024 batch=8 *> train_IR_dense4_obb1024.log
& $py -u g0107_eval.py val=dense4 "arms=seg:IR_dense4_seg:640,seg1024:IR_dense4_seg1024:1024,obb:IR_dense4_obb:640,obb1024:IR_dense4_obb1024:1024" *> dense4_eval.log
"DENSE4 DONE" | Out-File dense4_done.txt
