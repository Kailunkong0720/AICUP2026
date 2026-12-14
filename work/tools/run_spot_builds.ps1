# Wait for run_final_1024.ps1, then build S (color threshold 0.2) and T / U (color hotspots by local spot score).
# (ASCII-only comments: Windows PowerShell 5.1 misreads UTF-8 without BOM.)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_final_1024" }) { Start-Sleep 60 }

# S: same as Q, color threshold 0.2
& $py hybrid_ir.py preds_test_v2_2stage.json preds_test_ir1024_2stage.json preds_test_hybS_2stage.json hot=0.8 hot_color=0.2 *> spot_build.log
& $py build_submission.py preds=preds_test_hybS_2stage.json hotspot=0.8 hotspot_color=0.2 reasons=reasons_M.json out=submission_S.json *>> spot_build.log

# T / U: color panels judged by spot score (calibrated on G02: top-250 -> 11.61, top-300 -> 10.34)
& $py spot_as_hot.py preds_test_v2_2stage_spot.json preds_test_spotT.json spot=11.61 *>> spot_build.log
& $py hybrid_ir.py preds_test_spotT.json preds_test_ir1024_2stage.json preds_test_hybT_2stage.json hot=0.8 hot_color=0.5 *>> spot_build.log
& $py build_submission.py preds=preds_test_hybT_2stage.json hotspot=0.8 hotspot_color=0.5 reasons=reasons_M.json out=submission_T.json *>> spot_build.log

# V: stricter (top-190 on G02 -> 13.22, about 451 color hotspots)
& $py spot_as_hot.py preds_test_v2_2stage_spot.json preds_test_spotV.json spot=13.22 *>> spot_build.log
& $py hybrid_ir.py preds_test_spotV.json preds_test_ir1024_2stage.json preds_test_hybV_2stage.json hot=0.8 hot_color=0.5 *>> spot_build.log
& $py build_submission.py preds=preds_test_hybV_2stage.json hotspot=0.8 hotspot_color=0.5 reasons=reasons_M.json out=submission_V.json *>> spot_build.log

& $py spot_as_hot.py preds_test_v2_2stage_spot.json preds_test_spotU.json spot=10.34 *>> spot_build.log
& $py hybrid_ir.py preds_test_spotU.json preds_test_ir1024_2stage.json preds_test_hybU_2stage.json hot=0.8 hot_color=0.5 *>> spot_build.log
& $py build_submission.py preds=preds_test_hybU_2stage.json hotspot=0.8 hotspot_color=0.5 reasons=reasons_M.json out=submission_U.json *>> spot_build.log
