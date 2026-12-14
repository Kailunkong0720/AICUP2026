# Night 10/20 -> 10/21 (v2, after fixing the tile-fragment bug): EO panel recall experiments
# 1) fold-0 re-check of tiling with the containment/size filter  2) test candidates eoT2v2 / eoT3v2
# 3) fold-0 tiling parameter sweep  4) EO m-seg trained at 1600 on fold 0 + eval
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [night1020] " + $m) }
Log "v2 start: fold-0 tiling re-check with fragment filter"
& $py panel_tile_eval.py EO tiles=2 *> tile_v2.log
& $py panel_tile_eval.py EO tiles=3 *>> tile_v2.log
Log "fold-0 re-check done (tile_v2.log); test candidates"
& $py geo_eo.py set submission_TC_consq_best_eoL.json submission_TC_consq_eoT2v2.json run=EO_all_L tiles=2 *> geo_eoT2v2.log
& $py geo_eo.py set submission_TC_consq_best_eoL.json submission_TC_consq_eoT3v2.json run=EO_all_L tiles=3 *> geo_eoT3v2.log
Log "test candidates done (geo_eoT2v2.log, geo_eoT3v2.log); sweep"
& $py panel_tile_eval.py EO tiles=2 conf_extra=0.5 *> tile_sweep.log
& $py panel_tile_eval.py EO tiles=2 conf_extra=0.8 *>> tile_sweep.log
& $py panel_tile_eval.py EO tiles=4 *>> tile_sweep.log
& $py panel_tile_eval.py EO tiles=0 imgsz_full=1600 *>> tile_sweep.log
& $py panel_tile_eval.py EO tiles=0 imgsz_full=1920 *>> tile_sweep.log
& $py panel_tile_eval.py EO tiles=3 imgsz_full=1600 *>> tile_sweep.log
Log "sweep done (tile_sweep.log); training EO_f0_1600"
& $py eo_hr_train.py name=EO_f0_1600 imgsz=1600 *> eo_f0_1600.log
$env:PANEL_IMGSZ = "1600"
& $py panel_tile_eval.py EO tiles=0 run=EO_f0_1600 *> tile_eval_1600.log
& $py panel_tile_eval.py EO tiles=2 run=EO_f0_1600 *>> tile_eval_1600.log
& $py panel_tile_eval.py EO tiles=3 run=EO_f0_1600 *>> tile_eval_1600.log
Log "EO_f0_1600 done (tile_eval_1600.log)"
