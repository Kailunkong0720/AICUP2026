# New order (user 10/20 19:20): after yolo11m v1 finishes -> evaluate v1 (in parallel) + train v3 (test palette) (v1 data + ThermoSolar-PV) -> evaluate v2 -> yolo26m on v3 data -> evaluate
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [ext] " + $m) }
while (Get-Process -Id 23440 -ErrorAction SilentlyContinue) { Start-Sleep 30 }
Log "v1 (yolo11m) finished; eval v1 in parallel, train v3 (test palette)"
$ev = Start-Process powershell -WindowStyle Hidden -PassThru -ArgumentList ("-NoProfile -ExecutionPolicy Bypass -File " + (Join-Path $PSScriptRoot "run_ext_eval_v1.ps1"))
& $py ext_det_train.py name=ext_hot3_m model=yolo11m epochs=40 batch=16 data=yolo_hot3 *> ext_det_train_v3.log
& $py ext_det_eval.py run=ext_hot3_m *> ext_eval_v3.log
& $py ext_det_eval.py run=ext_hot3_m tiles=2 *> ext_eval_v3_t2.log
Log "v3 done (ext_eval_v3*.log); training yolo26m on v3 data"
& $py ext_det_train.py name=ext_hot3_26m model=yolo26m epochs=40 batch=16 data=yolo_hot3 *> ext_det_train_26m.log
& $py ext_det_eval.py run=ext_hot3_26m *> ext_eval_26m.log
& $py ext_det_eval.py run=ext_hot3_26m tiles=2 *> ext_eval_26m_t2.log
Log "yolo26m done (ext_eval_26m*.log)"

