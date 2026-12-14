# Build an add-only candidate from a hot-spot detector: test-set panel scores -> merge -> select (detector field with tie-averaged rank)
# usage: powershell -File make_ext_cand.ps1 <run> <field> <tiles> <weight> <name>
param([string]$run, [string]$field, [int]$tiles, [string]$w, [string]$name)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
$log = "cand_" + $name + ".log"
& $py ext_det_test.py run=$run field=$field tiles=$tiles *> $log
& $py merge_side.py ("side_" + $field + ".json") *>> $log
$J = "hot_ccq,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3"
& $py field_agree.py ($J + "," + $field) *>> $log
& $py hot_physics.py judges ("vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3," + $field) *>> $log
& $py build_variant.py $name ("color=" + $J + "," + $field + "~") ("w=1.5,1.5,0.5,0.5,0.5,1.5," + $w) *>> $log
Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [ext] candidate " + $name + " built (" + $log + ")")
