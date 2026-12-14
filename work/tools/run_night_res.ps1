# Resolution sweep for inference (night 10/20): EO 2560 (+3x3), IR 1600 / 1920
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [res] " + $m) }
Log "start"
& $py panel_tile_eval.py IR tiles=0 imgsz_full=1600 *> res_sweep.log
& $py panel_tile_eval.py IR tiles=0 imgsz_full=1920 *>> res_sweep.log
& $py panel_tile_eval.py EO tiles=0 imgsz_full=2560 *>> res_sweep.log
& $py panel_tile_eval.py EO tiles=3 imgsz_full=2560 *>> res_sweep.log
& $py panel_tile_eval.py EO tiles=3 imgsz_full=2240 *>> res_sweep.log
Log "done (res_sweep.log)"
