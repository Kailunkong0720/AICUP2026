# EO fold-0 model trained at 1600 (shares GPU with the user's chess training): batch 2, fall back to batch 1 on OOM; then fold-0 evals
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [eo1600] " + $m) }
Log "train EO_f0_1600 batch 1 (mem fraction 0.9)"
& $py eo_hr_train.py name=EO_f0_1600 imgsz=1600 batch=1 *> eo_f0_1600.log
$oom = Select-String -Path eo_f0_1600.log -Pattern "out of memory|OutOfMemory" -Quiet -Encoding Unicode
if ($oom -or -not (Test-Path runs\EO_f0_1600\weights\best.pt)) {
    Log "batch 2 failed (OOM=$oom); retry batch 1"
    Remove-Item -Recurse -Force runs\EO_f0_1600 -ErrorAction SilentlyContinue
    & $py eo_hr_train.py name=EO_f0_1600 imgsz=1600 batch=1 *> eo_f0_1600.log
}
Log "training done; fold-0 evals"
$env:PANEL_IMGSZ = "1600"
& $py panel_tile_eval.py EO tiles=0 run=EO_f0_1600 *> tile_eval_1600.log
& $py panel_tile_eval.py EO tiles=3 run=EO_f0_1600 *>> tile_eval_1600.log
& $py panel_tile_eval.py EO tiles=0 run=EO_f0_1600 imgsz_full=1920 *>> tile_eval_1600.log
& $py panel_tile_eval.py EO tiles=3 run=EO_f0_1600 imgsz_full=1920 *>> tile_eval_1600.log
Log "EO_f0_1600 evals done (tile_eval_1600.log)"

