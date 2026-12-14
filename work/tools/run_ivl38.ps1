# 11/18: InternVL3.5-38B hotspot judge (stream4bit loader: all 4-bit, overflow layers streamed from RAM). ASCII-only.
# Steps: backup preds -> score top-3000 color panels into field ivl38 (covers all 1,800 panels fs_eval screens;
# top-1400 covered only 1,366) -> fs_eval screen (adopt only if boundary swaps beat random: kf-in < 11, kt-out < 19)
# -> color val AUC (information only, last).
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
$prog = "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
if (-not (Test-Path preds_test_tta.bak_ivl38.json)) { Copy-Item preds_test_tta.json preds_test_tta.bak_ivl38.json }
Note "START ivl38 scoring (top 3000 color)"
& $py -u vlm_hotspot.py test preds_test_tta.json model=ivl38 topk=3000 field=ivl38 out=preds_test_tta.json 2>&1 | Out-File vlm_ivl38.log -Encoding utf8
Note "END ivl38 scoring exit=$LASTEXITCODE"
$env:FS_EXTRA = "ivl38"
& $py -u fs_eval.py 2>&1 | Out-File fs_eval_ivl38.log -Encoding utf8
Note "IVL38 SCREEN DONE"
& $py -u vlm_hotspot.py val src=color n=600 model=ivl38 2>&1 | Out-File vlm_val_ivl38.log -Encoding utf8
Note "IVL38 DONE"
