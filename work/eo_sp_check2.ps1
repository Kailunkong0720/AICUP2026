# 11/11: the unseen-site check student _spxG04 (lr 3e-4, clip 1) diverged at epoch 8 (train .0027 -> .0050, never recovered),
# so its G04 score says nothing about overfitting. Retrain it with the stable recipe (lr 1.5e-4, clip 1) after the EO SP queue.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function WaitFree($gb) { while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt $gb) { Start-Sleep -Seconds 60 } }
while (-not ((Get-Content $prog -Raw -Encoding UTF8) -match 'EO SP QUEUE DONE')) { Start-Sleep -Seconds 120 }
WaitFree 16
$env:QR_PSEUDO = "FINAL_submission_colqSP5sol.json"; $env:QR_PSEUDO_VAL = "pseudo_val_EO_xG04.json"
$env:QR_LR = "1.5e-4"; $env:QR_CLIP = "1.0"
Note "START eospxG04b (lr 1.5e-4)"
& $py quad_refine.py train mod=EO tag=_spxG04b excl=G04 *> day_eospxG04b.log
Note "END   eospxG04b exit=$LASTEXITCODE"
foreach ($v in "QR_PSEUDO", "QR_PSEUDO_VAL", "QR_LR", "QR_CLIP") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
& $py quad_refine.py val mod=EO tag=_spxG04b its=1 scales=1.0 *> eo_sp_valxG04b.log
Note "EO SP CHECK2 DONE"
