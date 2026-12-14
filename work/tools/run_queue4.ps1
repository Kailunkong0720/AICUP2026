# 11/19 night: after queue3 (IR OBB 1024 + EOP re-run), build the dense candidate:
# auto_chain obb=tilt eo=pick dense=1 -> submission_AUTO_OBBT_EOP_D.json. ASCII-only.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
while (-not (Test-Path eop_rerun_done.txt)) { Start-Sleep -Seconds 60 }
$py = "..\.venv\Scripts\python"
& $py -u auto_chain.py obb=tilt eo=pick dense=1 *> auto_chain_eop_d.log
"EOP D DONE" | Out-File eop_d_done.txt
