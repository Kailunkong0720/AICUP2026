# EO full-resolution (1920) base pass + tiles: fold-0 eval, then test candidates (night 10/20)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [night1920] " + $m) }
Log "fold-0: full1920 + tiles"
& $py panel_tile_eval.py EO tiles=3 imgsz_full=1920 *> tile_1920.log
& $py panel_tile_eval.py EO tiles=2 imgsz_full=1920 *>> tile_1920.log
Log "fold-0 done (tile_1920.log); test candidates"
& $py geo_eo.py set submission_TC_consq_best_eoL.json submission_TC_consq_eoF19.json run=EO_all_L tiles=0 imgsz_full=1920 *> geo_eoF19.log
& $py geo_eo.py set submission_TC_consq_best_eoL.json submission_TC_consq_eoF19T3.json run=EO_all_L tiles=3 imgsz_full=1920 *> geo_eoF19T3.log
Log "test candidates done (geo_eoF19.log, geo_eoF19T3.log)"
