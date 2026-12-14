# After the InternVL download and the timm classifier jobs finish: score color test panels with InternVL3.5-8B (3 crops).
# ASCII-only comments.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "download_internvl|run_timm_archs" }) { Start-Sleep 30 }
& $py vlm_hotspot.py test preds_test_tta.json model=ivl field=vlmI out=preds_test_tta.json *> vlm_ivl.log
& $py vlm_hotspot.py test preds_test_tta.json model=ivl flip=1 field=vlmI_f out=preds_test_tta.json *>> vlm_ivl.log
& $py vlm_hotspot.py test preds_test_tta.json model=ivl pad=0.6 field=vlmI_p6 out=preds_test_tta.json *>> vlm_ivl.log
