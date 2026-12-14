# 11/18: extend InternVL-38B scoring from top-1400 to top-3000 so it covers all 1,800 panels fs_eval screens
# (top-1400 covered only 1,366 of them; unscored panels count as 0 = unfair). ASCII-only.
# Waits for run_ivl38.ps1 to note "IVL38 DONE", then scores ranks 1401-3000 (topk_prev keeps the first 1400) and re-screens.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
$prog = "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
while (-not (Select-String -Path $prog -Pattern 'IVL38 DONE' -Quiet)) { Start-Sleep 60 }
Note "START ivl38 ext scoring (ranks 1401-3000)"
& $py -u vlm_hotspot.py test preds_test_tta.json model=ivl38 topk=3000 topk_prev=1400 field=ivl38 out=preds_test_tta.json *> vlm_ivl38_ext.log
Note "END ivl38 ext exit=$LASTEXITCODE"
$env:FS_EXTRA = "ivl38"
& $py -u fs_eval.py *> fs_eval_ivl38_full.log
Note "IVL38 EXT DONE"
