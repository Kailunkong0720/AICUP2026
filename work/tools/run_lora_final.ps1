# After the G02 LoRA evaluation finishes: train the final LoRA on all data, then score color test panels.
# (ASCII-only comments: Windows PowerShell 5.1 misreads UTF-8 without BOM.)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "vlm_lora.py eval" }) { Start-Sleep 30 }

& $py vlm_lora.py train name=all epochs=1 *> lora_all.log
& $py vlm_hotspot.py test preds_test_tta.json adapter=runs\vlm_lora_all field=vlm_ft out=preds_test_tta.json *> lora_test_score.log
