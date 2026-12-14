# Qwen3.8-27B on color panels: wait for download, probe answer format, then 3 TTA passes (orig / flip / pad 0.6)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "download_vlm.ps1 Qwen/Qwen3.8" }) { Start-Sleep 60 }
& $py vlm_probe.py model=q38 *> vlm_probe_q38.log
& $py vlm_hotspot.py test preds_test_tta.json model=q38 field=q38 out=preds_test_tta.json *> vlm_q38.log
& $py vlm_hotspot.py test preds_test_tta.json model=q38 flip=1 field=q38_f out=preds_test_tta.json *>> vlm_q38.log
& $py vlm_hotspot.py test preds_test_tta.json model=q38 pad=0.6 field=q38_p6 out=preds_test_tta.json *>> vlm_q38.log
& $py avg_fields.py q38_avg=q38,q38_f,q38_p6 *>> vlm_q38.log
& $py field_agree.py hot_cc,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg *>> vlm_q38.log
& $py hot_physics.py judges vlm_avg,vlm8_avg,vlmI_avg3,q38_avg *>> vlm_q38.log
