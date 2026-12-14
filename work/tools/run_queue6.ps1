# Sequential follow-up after the pre-existing solar queue5 training.
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
while (-not (Test-Path eo_obbL_done.txt)) { Start-Sleep -Seconds 60 }
$py = "..\.venv\Scripts\python"
& $py -u train_obb.py train IR data=datasets_obb\IR\dense4.yaml name=IR_dense4_obb1280_retry imgsz=1280 batch=4 *> train_IR_dense4_obb1280_retry.log
if ($LASTEXITCODE -ne 0) { throw "IR OBB1280 training failed: $LASTEXITCODE" }
& $py -u g0107_eval.py val=dense4 "arms=seg:IR_dense4_seg:640,obb1024:IR_dense4_obb1024:1024,obb1280:IR_dense4_obb1280_retry:1280" *> dense4_obb1280_retry_eval.log
if ($LASTEXITCODE -ne 0) { throw "IR OBB1280 formal-pipeline eval failed: $LASTEXITCODE" }
"IR OBB1280 retry and formal eval complete" | Out-File ir_obb1280_retry_done.txt
