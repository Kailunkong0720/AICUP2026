# Qwen3-VL-4B with module-level prompts (4 = whole panel / a third warmer than neighbours, 5 = abnormal vs neighbours), top-3000 color panels, pad 0.6
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [p45] " + $m) }
Log "4B prompt 4"
& $py vlm_hotspot.py test preds_test_tta.json model=4b topk=3000 prompt=4 pad=0.6 field=vlm_p4 out=preds_test_tta.json *> vlm_p45.log
Log "4B prompt 5"
& $py vlm_hotspot.py test preds_test_tta.json model=4b topk=3000 prompt=5 pad=0.6 field=vlm_p5 out=preds_test_tta.json *>> vlm_p45.log
Log "done"
