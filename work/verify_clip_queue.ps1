# 11/17: package rebuild for the new final IRsp3_clip (48 steps; step 48 = clip_build.py).
# The 11/14 IRsp3 other-machine sim was interrupted (machine restart) around step 40, so both checks run again here.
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
WaitFree 10
Note "START package (IRsp3_clip)"
Set-Location $root
& $py repro\make_package.py copy=D:\AICUP_repro_package *> (Join-Path $PSScriptRoot "make_package.log")
Note "END   package exit=$LASTEXITCODE"
Remove-Item -LiteralPath "D:\AICUP_repro_package\repro\expected\FINAL_submission_IRsp3.json" -ErrorAction SilentlyContinue
WaitFree 10
Note "START verify audit (IRsp3_clip)"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "repro\verify_package.ps1") -Pkg "D:\AICUP_repro_package" -Py $py -Audit *> (Join-Path $PSScriptRoot "verify_audit_clip.log")
Note "END   verify audit exit=$LASTEXITCODE"
Note "VERIFY CLIP DONE"
WaitFree 10
Note "START other-machine sim (IRsp3_clip)"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "repro\verify_package.ps1") -Pkg "D:\AICUP_repro_package" -Py $py -OtherMachine *> (Join-Path $PSScriptRoot "verify_other_clip.log")
Note "END   other-machine exit=$LASTEXITCODE"
Note "OTHER CLIP DONE"
