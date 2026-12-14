# 11/9 evening: SP3a (3 self-trained refiners) is the new best (0.8902778). One GPU job at a time.
#   1. SP5: 5-model ensemble (round-1 128/192/256 + round-2 128/192) -> candidate quickly, no training needed
#   2. package rebuild + verify for the new final colqSP3a
#   3. round-2 256 px refiner (pseudo = colqSP, lr 1.5e-4) -> SR3 (round-2 trio) and SP6 (all six)
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = Join-Path $PSScriptRoot "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function WaitFree($gb) { while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt $gb) { Start-Sleep -Seconds 60 } }
function Run($name, $envs, [string[]]$pyArgs) {
    WaitFree 10
    foreach ($k in $envs.Keys) { Set-Item "Env:$k" $envs[$k] }
    Note "START $name : $($pyArgs -join ' ')"
    & $py @pyArgs *> (Join-Path $PSScriptRoot "day_$name.log")
    Note "END   $name exit=$LASTEXITCODE"
    foreach ($k in $envs.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
}
Note "sp5 queue started"
Run "SP5" @{} @("color_refine.py", "apply", "tags=_sp,_s192sp,_s256sp,_sp2,_s192sp2b", "residual=2", "out=submission_TC_colqSP5.json")
Note "SP5 DONE"
WaitFree 10
Note "START package"
Set-Location $root
& $py repro\make_package.py copy=D:\AICUP_repro_package *> (Join-Path $PSScriptRoot "make_package.log")
Remove-Item -LiteralPath "D:\AICUP_repro_package\repro\expected\FINAL_submission_colqSPa.json" -ErrorAction SilentlyContinue
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "repro\verify_package.ps1") -Pkg "D:\AICUP_repro_package" -Py $py -Audit *> (Join-Path $PSScriptRoot "verify_audit_SP3a.log")
Note "END   package exit=$LASTEXITCODE"
Note "VERIFY SP3A DONE"
Set-Location $PSScriptRoot
$r2 = @{QR_PSEUDO = "submission_TC_colqSP.json"; QR_PSEUDO_SHIFT = "-0.473,-0.545"; QR_S = "256"; QR_LR = "1.5e-4"}
Run "sr2_256" $r2 @("color_refine.py", "train", "tag=_s256sp2")
Run "SR3" @{} @("color_refine.py", "apply", "tags=_sp2,_s192sp2b,_s256sp2", "residual=2", "out=submission_TC_colqSR3.json")
Run "SP6" @{} @("color_refine.py", "apply", "tags=_sp,_s192sp,_s256sp,_sp2,_s192sp2b,_s256sp2", "residual=2", "out=submission_TC_colqSP6.json")
Note "QUEUE4 DONE"
