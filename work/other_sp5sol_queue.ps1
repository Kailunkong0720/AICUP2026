# 11/11: after the byte-identical package verify for colqSP5sol, simulate another computer
# (torch on CPU, no AVX2/AVX-512 in OpenCV/NumPy, 4 threads) and compare with the expected final within tolerance.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = Join-Path $PSScriptRoot "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
while (-not ((Get-Content $prog -Raw -Encoding UTF8) -match 'VERIFY SP5SOL DONE')) { Start-Sleep -Seconds 120 }
while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt 10) { Start-Sleep -Seconds 60 }
Note "START other-machine sim (SP5sol)"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "repro\verify_package.ps1") -Pkg "D:\AICUP_repro_package" -Py $py -OtherMachine *> (Join-Path $PSScriptRoot "verify_other_SP5sol.log")
Note "END   other-machine exit=$LASTEXITCODE"
Note "OTHER SP5SOL DONE"
