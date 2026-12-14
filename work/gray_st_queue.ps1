# 11/12: offline transductive validation of gray hotspot classifier self-training (gray_st_val.py), folds 0/1/2, lambda 0.5 / 1, 3 seeds.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt 8) { Start-Sleep -Seconds 60 }
Note "START gray self-training val"
& $py gray_st_val.py folds=0,1,2 lam=0.5,1 seeds=0,1,2 *> gray_st_val.log
Note "END   gray self-training val exit=$LASTEXITCODE"
Note "GRAY ST VAL DONE"
