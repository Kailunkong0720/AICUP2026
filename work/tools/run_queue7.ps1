$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
while (-not (Test-Path ir_obb1280_retry_done.txt)) { Start-Sleep -Seconds 60 }
$py = "..\.venv\Scripts\python"
& $py -u close_repair.py test_eo base=FINAL_submission_AUTO_OBBT_EOP.json out=codex_aicup_upload/submission_AUTO_OBBT_EOP_EOrepair.json refine=,_s192,_s256 holes=1 *> eo_repair_candidate.log
if ($LASTEXITCODE -ne 0) { throw "EO repair build failed: $LASTEXITCODE" }
& $py -u verify_eo_candidate.py *> verify_eo_candidate.log
if ($LASTEXITCODE -ne 0) { throw "EO repair audit failed: $LASTEXITCODE" }
"EO repair candidate built and audited" | Out-File eo_repair_candidate_done.txt
