# 11/8: verify the package rebuilds colqSPa byte-identically, then more real-color self-training. One GPU job at a time.
#   A. 256 px self-trained refiner (pseudo = colqS3, lr 1.5e-4 as recommended for 256+) -> colqSP3 (3 models, like the S3 final)
#   B. second self-training round: pseudo = colqSP (raw apply output of the round-1 models), same shift -> colqSR2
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
Note "sp2 queue started"
WaitFree 10
Note "START package"
Set-Location $root
& $py repro\make_package.py copy=D:\AICUP_repro_package *> (Join-Path $PSScriptRoot "make_package.log")
Remove-Item -LiteralPath "D:\AICUP_repro_package\repro\expected\FINAL_submission_colqP4.json" -ErrorAction SilentlyContinue
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "repro\verify_package.ps1") -Pkg "D:\AICUP_repro_package" -Py $py -Audit *> (Join-Path $PSScriptRoot "verify_audit_SPa.log")
Note "END   package exit=$LASTEXITCODE"
Note "VERIFY SPA DONE"
Set-Location $PSScriptRoot
$p256 = @{QR_PSEUDO = "FINAL_submission_colqS3.json"; QR_PSEUDO_SHIFT = "-0.473,-0.545"; QR_S = "256"; QR_LR = "1.5e-4"}
Run "sp256" $p256 @("color_refine.py", "train", "tag=_s256sp")
Run "SP3" @{} @("color_refine.py", "apply", "tags=_sp,_s192sp,_s256sp", "residual=2", "out=submission_TC_colqSP3.json")
Note "SP3 DONE"
$r2 = @{QR_PSEUDO = "submission_TC_colqSP.json"; QR_PSEUDO_SHIFT = "-0.473,-0.545"}
Run "sr2_128" $r2 @("color_refine.py", "train", "tag=_sp2")
$r2b = $r2.Clone(); $r2b["QR_S"] = "192"
Run "sr2_192" $r2b @("color_refine.py", "train", "tag=_s192sp2")
Run "SR2" @{} @("color_refine.py", "apply", "tags=_sp2,_s192sp2", "residual=2", "out=submission_TC_colqSR2.json")
Note "QUEUE2 DONE"
