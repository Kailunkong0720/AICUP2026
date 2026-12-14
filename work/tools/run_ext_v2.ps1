# Hot-spot detector v2 (v1 data + ThermoSolar-PV colorized): train yolo11m after the yolo26m run finishes, then evaluate on our GT panels
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [ext2] " + $m) }
while (-not (Select-String -Path night_master.log -Pattern "\[ext\] yolo26m done" -Quiet)) { Start-Sleep 60 }
Log "training v2 detector (yolo11m, v1 + ThermoSolar-PV)"
& $py ext_det_train.py name=ext_hot2_m model=yolo11m epochs=40 batch=16 data=yolo_hot2 *> ext_det_train_v2.log
& $py ext_det_eval.py run=ext_hot2_m *> ext_eval_v2.log
& $py ext_det_eval.py run=ext_hot2_m tiles=2 *> ext_eval_v2_t2.log
Log "v2 done (ext_eval_v2*.log)"
