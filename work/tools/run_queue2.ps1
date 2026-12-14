# 11/19: queue v2 (user wants to test EO OBB on the leaderboard first).
# 1) wait for the running IR_dense4_seg training, 2) production EO OBB (942 / 104 split, 40 epochs),
# 3) the remaining dense-site trainings + evaluation. ASCII-only.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
while (Get-Process -Id 1792 -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 30 }
$py = "..\.venv\Scripts\python"
& $py -u train_obb.py train104 EO name=EO_obb epochs=40 *> train_EO_obb.log
"EO OBB DONE" | Out-File eo_obb_done.txt
& $py -u train_obb.py train IR data=datasets_obb\IR\dense4.yaml name=IR_dense4_obb *> train_IR_dense4_obb.log
& $py -u train.py IR 100 data=dense4 name=IR_dense4_seg1024 imgsz=1024 batch=8 *> train_IR_dense4_seg1024.log
& $py -u train_obb.py train IR data=datasets_obb\IR\dense4.yaml name=IR_dense4_obb1024 imgsz=1024 batch=8 *> train_IR_dense4_obb1024.log
& $py -u g0107_eval.py val=dense4 "arms=seg:IR_dense4_seg:640,seg1024:IR_dense4_seg1024:1024,obb:IR_dense4_obb:640,obb1024:IR_dense4_obb1024:1024" *> dense4_eval.log
"DENSE4 DONE" | Out-File dense4_done.txt
