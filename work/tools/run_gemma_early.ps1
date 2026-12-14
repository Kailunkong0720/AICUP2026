# As soon as Gemma pass 1 is written (queue moves on to pass 2), build single-pass add-only candidates (read-only on preds)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:CUDA_VISIBLE_DEVICES = ""
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [gemma-early] " + $m) }
while (-not (Select-String -Path night_master.log -Pattern "\[gemma\] pass 2" -Quiet)) { Start-Sleep 60 }
Start-Sleep 20
& $py field_agree.py hot_ccq,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3,g4 *> gemma_early.log
& $py hot_physics.py judges vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3,g4 *>> gemma_early.log
& $py build_variant.py g4small1 color=hot_ccq,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3,g4 w=1.5,1.5,0.5,0.5,0.5,1.5,0.5 *>> gemma_early.log
& $py build_variant.py g4eq1 color=hot_ccq,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3,g4 w=1.5,1.5,0.5,0.5,0.5,1.5,1.5 *>> gemma_early.log
Log "single-pass candidates built (g4small1, g4eq1)"
