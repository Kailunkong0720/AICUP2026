# 11/11: package rebuild + verify for the new final colqSP5sol (40 steps).
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = Join-Path $PSScriptRoot "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt 10) { Start-Sleep -Seconds 60 }
Note "START package (SP5sol)"
Set-Location $root
& $py repro\make_package.py copy=D:\AICUP_repro_package *> (Join-Path $PSScriptRoot "make_package.log")
Remove-Item -LiteralPath "D:\AICUP_repro_package\repro\expected\FINAL_submission_colqSP3T4a.json" -ErrorAction SilentlyContinue
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "repro\verify_package.ps1") -Pkg "D:\AICUP_repro_package" -Py $py -Audit *> (Join-Path $PSScriptRoot "verify_audit_SP5sol.log")
Note "END   package exit=$LASTEXITCODE"
Note "VERIFY SP5SOL DONE"
