# 11/13 night: multi-view outline fusion check (idea from LoViF 2026 multi-observation teams: GIST-IVL, AIIA-Lab, ULR).
# Unseen-site models only (trained without that site's GT). Output: mv_outline_val.log. Inference only (small GPU use).
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function WaitFree($gb) { while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt $gb) { Start-Sleep -Seconds 60 } }
foreach ($v in "QR_PSEUDO", "QR_PSEUDO_VAL", "QR_S", "QR_LR", "QR_CLIP", "QR_APPLY_TTA", "QR_DROP_PATH", "QR_GROUPS", "QR_TTA", "QR_FUSE", "QR_EMA", "CUDA_VISIBLE_DEVICES") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
WaitFree 8
Note "START MV outline val"
& {
    "=== IR G04 (close-up), model _spxG04 (no G04 GT)"; & $py mv_outline_val.py mod=IR grp=G04 tags=_spxG04
    "=== IR G02 (dense far-shot), model _spxG02 (no G02 GT)"; & $py mv_outline_val.py mod=IR grp=G02 tags=_spxG02
    "=== EO G04, model _spxG04b (no G04 GT)"; & $py mv_outline_val.py mod=EO grp=G04 tags=_spxG04b
    "=== IR G04 seed 1 (repeat with other start noise)"; & $py mv_outline_val.py mod=IR grp=G04 tags=_spxG04 seed=1
} *> mv_outline_val.log
Note "END   MV outline val exit=$LASTEXITCODE"
Note "MV VAL DONE"
