# Gemma-4-31B (Google) as an ADDITIONAL color judge: wait for download, probe, 3 views on top-3000, checks, add-only candidates
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [gemma] " + $m) }
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "download_vlm.ps1 google/gemma" }) { Start-Sleep 60 }
Log "download done; probe"
& $py vlm_probe.py model=g4 *> vlm_probe_g4.log
Log "pass 1 (orig)"
& $py vlm_hotspot.py test preds_test_tta.json model=g4 topk=3000 field=g4 out=preds_test_tta.json *> vlm_g4.log
Log "pass 2 (flip)"
& $py vlm_hotspot.py test preds_test_tta.json model=g4 topk=3000 flip=1 field=g4_f out=preds_test_tta.json *>> vlm_g4.log
Log "pass 3 (pad 0.6)"
& $py vlm_hotspot.py test preds_test_tta.json model=g4 topk=3000 pad=0.6 field=g4_p6 out=preds_test_tta.json *>> vlm_g4.log
& $py avg_fields.py g4_avg3=g4,g4_f,g4_p6 *>> vlm_g4.log
& $py field_agree.py hot_ccq,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3,g4_avg3 *>> vlm_g4.log
& $py hot_physics.py judges vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3,g4_avg3 *>> vlm_g4.log
& $py build_variant.py g4small color=hot_ccq,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3,g4_avg3 w=1.5,1.5,0.5,0.5,0.5,1.5,0.5 *>> vlm_g4.log
& $py build_variant.py g4eq color=hot_ccq,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3,g4_avg3 w=1.5,1.5,0.5,0.5,0.5,1.5,1.5 *>> vlm_g4.log
Log "gemma done"
