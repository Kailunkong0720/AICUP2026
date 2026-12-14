# 11/8 evening: the round-2 192 px self-training run (_s192sp2, lr 3e-4) diverged at epoch 6 and only kept its epoch-4 checkpoint.
# Retrain it at lr 1.5e-4 (stable for 256), then rebuild the round-2 pair -> colqSR2b.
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
Note "sr2b queue started"
$r2 = @{QR_PSEUDO = "submission_TC_colqSP.json"; QR_PSEUDO_SHIFT = "-0.473,-0.545"; QR_S = "192"; QR_LR = "1.5e-4"}
Run "sr2_192b" $r2 @("color_refine.py", "train", "tag=_s192sp2b")
Run "SR2b" @{} @("color_refine.py", "apply", "tags=_sp2,_s192sp2b", "residual=2", "out=submission_TC_colqSR2b.json")
Note "QUEUE3 DONE"
