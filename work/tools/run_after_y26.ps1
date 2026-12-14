# After the YOLO26 EO fold-0 run: high-resolution VLM crops (Qwen3-VL-4B, long side 672) on color panels
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_eo_y26" }) { Start-Sleep 60 }
& $py vlm_hotspot.py test preds_test_tta.json long=672 field=vlm_hr out=preds_test_tta.json *> vlm_hr.log
& $py vlm_hotspot.py test preds_test_tta.json long=672 flip=1 field=vlm_hr_f out=preds_test_tta.json *>> vlm_hr.log
& $py avg_fields.py vlm_hr_avg=vlm_hr,vlm_hr_f *>> vlm_hr.log
& $py field_agree.py hot_cc,an_knn,vlm_avg,vlm_hr_avg,vlm8_avg,vlmI_avg3 *>> vlm_hr.log
