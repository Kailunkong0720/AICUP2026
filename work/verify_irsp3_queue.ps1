# 11/13: package rebuild for the new final IRsp3 (47 steps).
# Each backbone training process commits ~17 GB (cached EO images), so the package work waits until the backbone queue is done.
# 1) make_package (copy) -> 2) byte-identical verify + audit (GPU) -> 3) simulate another computer
# (torch on CPU, no AVX2/AVX-512, 4 threads). 2) and 3) write into the same package folder, so they run one after the other.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = Join-Path $PSScriptRoot "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function WaitFree($gb) { while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt $gb) { Start-Sleep -Seconds 60 } }
function WaitNote($pat) { while (-not ((Get-Content $prog -Raw -Encoding UTF8) -match $pat)) { Start-Sleep -Seconds 120 } }
# 11/13 21:50: moved behind the SGCR (DINOv2) students and their val, which use the GPU and ~17 GB commit.
WaitNote 'SGCR QUEUE DONE'
WaitFree 10
Note "START package (IRsp3)"
Set-Location $root
& $py repro\make_package.py copy=D:\AICUP_repro_package *> (Join-Path $PSScriptRoot "make_package.log")
Remove-Item -LiteralPath "D:\AICUP_repro_package\repro\expected\FINAL_submission_EOsp.json" -ErrorAction SilentlyContinue
Note "END   package exit=$LASTEXITCODE"
WaitFree 10
Note "START verify audit (IRsp3)"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "repro\verify_package.ps1") -Pkg "D:\AICUP_repro_package" -Py $py -Audit *> (Join-Path $PSScriptRoot "verify_audit_IRsp3.log")
Note "END   verify audit exit=$LASTEXITCODE"
Note "VERIFY IRSP3 DONE"
WaitFree 10
Note "START other-machine sim (IRsp3)"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "repro\verify_package.ps1") -Pkg "D:\AICUP_repro_package" -Py $py -OtherMachine *> (Join-Path $PSScriptRoot "verify_other_IRsp3.log")
Note "END   other-machine exit=$LASTEXITCODE"
Note "OTHER IRSP3 DONE"
