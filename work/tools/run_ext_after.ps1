# After the yolo11m hot-spot detector finishes: evaluate on our GT panels (full / 2x2 tiles), then train yolo26m version (Datature: better small objects)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [ext] " + $m) }
while (Get-Process -Id 23440 -ErrorAction SilentlyContinue) { Start-Sleep 30 }
Log "yolo11m detector finished; evaluating"
& $py ext_det_eval.py run=ext_hot_m *> ext_eval_m.log
& $py ext_det_eval.py run=ext_hot_m tiles=2 *> ext_eval_m_t2.log
& $py ext_det_eval.py run=ext_hot_m tiles=3 cls= *> ext_eval_m_t3.log
Log "eval done (ext_eval_m*.log); training yolo26m"
& $py ext_det_train.py name=ext_hot_26m model=yolo26m epochs=40 batch=16 *> ext_det_train_26m.log
& $py ext_det_eval.py run=ext_hot_26m *> ext_eval_26m.log
& $py ext_det_eval.py run=ext_hot_26m tiles=2 *> ext_eval_26m_t2.log
Log "yolo26m done (ext_eval_26m*.log)"
