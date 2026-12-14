# Leave-two-sites-out validation of the larger EO OBB detector, strictly serial after queue7.
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
while (-not (Test-Path eo_repair_candidate_done.txt)) { Start-Sleep -Seconds 60 }
$py = "..\.venv\Scripts\python"
& $py -u train_obb.py train EO data=datasets_obb\EO\g0107.yaml name=EO_g0107_obbL imgsz=1280 batch=2 size=l epochs=40 *> train_EO_g0107_obbL.log
if ($LASTEXITCODE -ne 0) { throw "EO G01/G07 OBB-L training failed: $LASTEXITCODE" }
& $py -u eo_g0107_eval.py seg=EO_g0107_seg obb=EO_g0107_obbL dump=eo_g0107_obbL.pkl *> eo_g0107_obbL_eval.log
if ($LASTEXITCODE -ne 0) { throw "EO G01/G07 OBB-L site-holdout eval failed: $LASTEXITCODE" }
"EO G01/G07 OBB-L holdout eval complete" | Out-File eo_g0107_obbL_eval_done.txt
