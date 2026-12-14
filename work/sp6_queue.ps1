# 11/9 evening: round-2 self-training lost on the leaderboard (SR2ba 0.8902251), adding round-1 models won twice.
# So push the round-1 ensemble further. One GPU job at a time.
#   1. SP3T: the final's three round-1 refiners with left-right flip averaging (QR_APPLY_TTA=1), no training
#   2. seed-1 copies of the three round-1 refiners (same pseudo-labels colqS3) -> SP6s (six round-1 models)
#   3. package rebuild + verify for the current final colqSP3a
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
Note "sp6 queue started"
Run "SP3T" @{QR_APPLY_TTA = "1"} @("color_refine.py", "apply", "tags=_sp,_s192sp,_s256sp", "residual=2", "out=submission_TC_colqSP3T.json")
Note "SP3T DONE"
$ps = @{QR_PSEUDO = "FINAL_submission_colqS3.json"; QR_PSEUDO_SHIFT = "-0.473,-0.545"}
Run "spS1_128" $ps @("color_refine.py", "train", "tag=_spS1", "seed=1")
$p192 = $ps.Clone(); $p192["QR_S"] = "192"; $p192["QR_LR"] = "1.5e-4"
Run "spS1_192" $p192 @("color_refine.py", "train", "tag=_s192spS1", "seed=1")
$p256 = $ps.Clone(); $p256["QR_S"] = "256"; $p256["QR_LR"] = "1.5e-4"
Run "spS1_256" $p256 @("color_refine.py", "train", "tag=_s256spS1", "seed=1")
Run "SP6s" @{} @("color_refine.py", "apply", "tags=_sp,_s192sp,_s256sp,_spS1,_s192spS1,_s256spS1", "residual=2", "out=submission_TC_colqSP6s.json")
Note "SP6S DONE"
WaitFree 10
Note "START package"
Set-Location $root
& $py repro\make_package.py copy=D:\AICUP_repro_package *> (Join-Path $PSScriptRoot "make_package.log")
Remove-Item -LiteralPath "D:\AICUP_repro_package\repro\expected\FINAL_submission_colqSPa.json" -ErrorAction SilentlyContinue
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "repro\verify_package.ps1") -Pkg "D:\AICUP_repro_package" -Py $py -Audit *> (Join-Path $PSScriptRoot "verify_audit_SP3a.log")
Note "END   package exit=$LASTEXITCODE"
Note "VERIFY SP3A DONE"
Note "QUEUE5 DONE"
