# 11/12: package rebuild + byte-identical verify (with audit) for the new final EOsp (44 steps),
# then simulate another computer (torch on CPU, no AVX2/AVX-512, 4 threads) and compare within tolerance.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = Join-Path $PSScriptRoot "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function WaitFree($gb) { while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt $gb) { Start-Sleep -Seconds 60 } }
WaitFree 10
Note "START package (EOsp)"
Set-Location $root
& $py repro\make_package.py copy=D:\AICUP_repro_package *> (Join-Path $PSScriptRoot "make_package.log")
Remove-Item -LiteralPath "D:\AICUP_repro_package\repro\expected\FINAL_submission_colqSP5sol.json" -ErrorAction SilentlyContinue
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "repro\verify_package.ps1") -Pkg "D:\AICUP_repro_package" -Py $py -Audit *> (Join-Path $PSScriptRoot "verify_audit_EOsp.log")
Note "END   package exit=$LASTEXITCODE"
Note "VERIFY EOSP DONE"
WaitFree 10
Note "START other-machine sim (EOsp)"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "repro\verify_package.ps1") -Pkg "D:\AICUP_repro_package" -Py $py -OtherMachine *> (Join-Path $PSScriptRoot "verify_other_EOsp.log")
Note "END   other-machine exit=$LASTEXITCODE"
Note "OTHER EOSP DONE"
