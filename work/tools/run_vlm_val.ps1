# fold 0 上誠實比較：原分類器 vs VLM vs 混合（等 ensemble 跑完再用顯示卡）
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_ir_hires|run_ensemble" }) { Start-Sleep 60 }
& $py vlm_hotspot.py preds preds_of0_ir640_2stage.json *> vlm_of0.log
& $py val_mix.py preds_of0_ir640_2stage_vlm.json fold=0 n=150,200,250,300,350 *> val_mix_of0.log
