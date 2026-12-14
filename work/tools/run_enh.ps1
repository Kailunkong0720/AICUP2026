# Qwen3-VL-4B on enhanced crops (span = per-crop palette re-stretch, clahe = local contrast) for the top-3000 color panels
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [enh] " + $m) }
Log "4B span"
& $py vlm_hotspot.py test preds_test_tta.json model=4b topk=3000 enhance=span field=vlm_span out=preds_test_tta.json *> vlm_enh.log
Log "4B clahe"
& $py vlm_hotspot.py test preds_test_tta.json model=4b topk=3000 enhance=clahe field=vlm_clahe out=preds_test_tta.json *>> vlm_enh.log
Log "done"
