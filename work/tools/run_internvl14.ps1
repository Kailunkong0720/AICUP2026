# After the InternVL-14B download: score color test panels (orig + flip). ASCII-only comments.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "download_internvl14" }) { Start-Sleep 30 }
& $py vlm_hotspot.py test preds_test_tta.json model=ivl14 field=vlmJ out=preds_test_tta.json *> vlm_ivl14.log
& $py vlm_hotspot.py test preds_test_tta.json model=ivl14 flip=1 field=vlmJ_f out=preds_test_tta.json *>> vlm_ivl14.log
