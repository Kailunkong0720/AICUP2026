# 11/21: package rebuild for the final AUTO (step 27 = make_test_kinds + archived seam_calib + auto_chain, no manual edits).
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
Note "START package (auto)"
Set-Location $root
& $py repro\make_package.py copy=D:\AICUP_repro_package *> (Join-Path $PSScriptRoot "make_package_auto.log")
Note "END   package exit=$LASTEXITCODE"
foreach ($f in "FINAL_submission_IRsp3.json", "FINAL_submission_IRsp3_clip.json", "FINAL_submission_IRsp3_clip_cf2.json") {
    Remove-Item -LiteralPath (Join-Path "D:\AICUP_repro_package\repro\expected" $f) -ErrorAction SilentlyContinue
}
WaitFree 10
Note "START verify audit (auto)"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "repro\verify_package.ps1") -Pkg "D:\AICUP_repro_package" -Py $py -Audit *> (Join-Path $PSScriptRoot "verify_audit_auto.log")
Note "END   verify audit exit=$LASTEXITCODE"
Note "VERIFY AUTO DONE"
WaitFree 10
Note "START other-machine sim (auto)"
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "repro\verify_package.ps1") -Pkg "D:\AICUP_repro_package" -Py $py -OtherMachine *> (Join-Path $PSScriptRoot "verify_other_auto.log")
Note "END   other-machine exit=$LASTEXITCODE"
Note "OTHER AUTO DONE"
