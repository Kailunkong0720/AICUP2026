# Gemma recovery queue (pass 1 OOM'd at 17:2x; pass 2 flip still running on OLD code that fills out-of-topk with 0)
# 1) when pass 2 is written (run_gemma2 logs a NEW "pass 3"): fix fill of g4_f, build single-view candidates
# 2) when run_gemma2 finishes (NEW "gemma done"): build 2-view candidates, rerun pass 1 (new code: OOM retry + resume), build 3-view candidates
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [gemma3] " + $m) }
function Count($p) { @(Select-String -Path night_master.log -Pattern $p).Count }
$J = "hot_ccq,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3"
$W = "1.5,1.5,0.5,0.5,0.5,1.5"
$p3 = Count "\[gemma\] pass 3"
$gd = Count "\[gemma\] gemma done"
Log "queued (waiting for pass 2 to finish)"
while ((Count "\[gemma\] pass 3") -le $p3) { Start-Sleep 60 }
Start-Sleep 240
$env:CUDA_VISIBLE_DEVICES = ""
& $py fix_fill.py g4_f topk=3000 val=-100 *> gemma3.log
& $py field_agree.py "$J,g4_f" *>> gemma3.log
& $py hot_physics.py judges "vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3,g4_f" *>> gemma3.log
& $py build_variant.py g4f1small color="$J,g4_f" w="$W,0.5" *>> gemma3.log
& $py build_variant.py g4f1eq color="$J,g4_f" w="$W,1.5" *>> gemma3.log
Log "single-view candidates built (g4f1small, g4f1eq)"
while ((Count "\[gemma\] gemma done") -le $gd) { Start-Sleep 60 }
Start-Sleep 30
& $py avg_fields.py g4_avg2=g4_f,g4_p6 *>> gemma3.log
& $py field_agree.py "$J,g4_avg2" *>> gemma3.log
& $py hot_physics.py judges "vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3,g4_avg2" *>> gemma3.log
& $py build_variant.py g4v2small color="$J,g4_avg2" w="$W,0.5" *>> gemma3.log
& $py build_variant.py g4v2eq color="$J,g4_avg2" w="$W,1.5" *>> gemma3.log
Log "2-view candidates built (g4v2small, g4v2eq); rerun pass 1"
Remove-Item Env:\CUDA_VISIBLE_DEVICES
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
& $py vlm_hotspot.py test preds_test_tta.json model=g4 topk=3000 field=g4 out=preds_test_tta.json *> vlm_g4_p1.log
$env:CUDA_VISIBLE_DEVICES = ""
& $py avg_fields.py g4_avg3=g4,g4_f,g4_p6 *>> gemma3.log
& $py field_agree.py "$J,g4_avg3" *>> gemma3.log
& $py hot_physics.py judges "vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3,g4_avg3" *>> gemma3.log
& $py build_variant.py g4small color="$J,g4_avg3" w="$W,0.5" *>> gemma3.log
& $py build_variant.py g4eq color="$J,g4_avg3" w="$W,1.5" *>> gemma3.log
Log "3-view candidates built (g4small, g4eq); gemma3 done"
