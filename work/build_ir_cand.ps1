# 11/13: build a gray-IR-only candidate with a new IR refiner set (same chain as repro Step 24), swapped into a base final.
# Usage: powershell -File build_ir_cand.ps1 -ir "_sp,_s192sp,_s256sp,_cafsp" -name IRbbC [-base FINAL_submission_IRsp3.json] [-fuse median]
param([string]$ir, [string]$name, [string]$base = "FINAL_submission_IRsp3.json", [string]$fuse = "")
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
foreach ($v in "QR_PSEUDO", "QR_PSEUDO_VAL", "QR_S", "QR_LR", "QR_CLIP", "QR_APPLY_TTA", "QR_DROP_PATH", "QR_GROUPS", "QR_TTA", "QR_FUSE", "QR_EMA", "CUDA_VISIBLE_DEVICES") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
if ($fuse) { $env:QR_FUSE = $fuse }
"[1] quad_apply IR (gray only) ir=$ir fuse=$fuse"
& $py quad_apply.py base=FINAL_submission_ovfix.json "out=submission_TC_quad$name.json" mods=IR color=0 "ir=$ir"
Remove-Item Env:QR_FUSE -ErrorAction SilentlyContinue
"[2] dense_regrid dense,close"
& $py dense_regrid.py test "base=submission_TC_quad$name.json" "out=submission_TC_regrid$name.json" "kinds=dense,close"
"[3] gray_swap into $base"
& $py gray_swap.py "base=$base" "gray=submission_TC_regrid$name.json" "out=submission_TC_$name.json"
"done -> submission_TC_$name.json"
