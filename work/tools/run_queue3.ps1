# 11/19 night: 1) production gray IR OBB at 1024 (942 / 104 split, same as runs/IR_obb) for dense gray IR (dense-site check: OBB 1024 0.9578 vs seg 0.9477);
# 2) full re-run of auto_chain obb=tilt eo=pick to confirm the 11/20 upload file is reproducible. ASCII-only.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
& $py -u train_obb.py train IR data=datasets_obb\IR_v104\data.yaml name=IR_obb1024 imgsz=1024 batch=8 epochs=100 *> train_IR_obb1024.log
"IR OBB1024 DONE" | Out-File ir_obb1024_done.txt
& $py -u auto_chain.py obb=tilt eo=pick *> auto_chain_eop_rerun.log
"EOP RERUN DONE" | Out-File eop_rerun_done.txt
