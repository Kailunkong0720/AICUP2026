# 11/13: build an EO-only candidate on top of the current final with a new EO refiner set (same chain as repro Step 23).
# Usage: powershell -File build_eo_cand.ps1 -eo "_sp,_s192sp,_s256sp,_cafsp" -name EObbC [-base FINAL_submission_IRsp3.json] [-fuse median]
param([string]$eo, [string]$name, [string]$base = "FINAL_submission_IRsp3.json", [string]$fuse = "")
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
foreach ($v in "QR_PSEUDO", "QR_PSEUDO_VAL", "QR_S", "QR_LR", "QR_CLIP", "QR_APPLY_TTA", "QR_DROP_PATH", "QR_GROUPS", "QR_TTA", "QR_FUSE", "QR_EMA", "CUDA_VISIBLE_DEVICES") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
if ($fuse) { $env:QR_FUSE = $fuse }
"[1] quad_apply EO eo=$eo fuse=$fuse"
& $py quad_apply.py base=submission_TC_quadENS_IR.json "out=submission_TC_quad$name.json" mods=EO gate=1.0 "eo=$eo"
Remove-Item Env:QR_FUSE -ErrorAction SilentlyContinue
"[2] dense_regrid"
& $py dense_regrid.py test "base=submission_TC_quad$name.json" "out=submission_TC_regrid$name.json" "kinds=dense,close,EO"
"[3] close_repair test_eo"
& $py close_repair.py test_eo "base=submission_TC_regrid$name.json" "out=submission_TC_eorep$name.json" holes=1
"[4] eo_frag (CPU)"
$env:CUDA_VISIBLE_DEVICES = "-1"
& $py eo_frag.py test "base=submission_TC_eorep$name.json" "out=submission_TC_eofrag$name.json"
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
"[5] gray_swap part=eo into $base"
& $py gray_swap.py "base=$base" "gray=submission_TC_eofrag$name.json" "out=submission_TC_$name.json" part=eo
"done -> submission_TC_$name.json"
