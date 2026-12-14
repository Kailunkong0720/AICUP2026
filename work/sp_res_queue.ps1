# 11/10: gains in the color self-training ensemble came from different crop sizes (128/192/256) and flips, not from seeds.
# Fill in 160 and 224 px self-trained refiners (pseudo = colqS3, lr 1.5e-4) -> five sizes with 4-view flips -> colqSP5rT4.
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
Note "res queue started"
$p160 = @{QR_PSEUDO = "FINAL_submission_colqS3.json"; QR_PSEUDO_SHIFT = "-0.473,-0.545"; QR_S = "160"; QR_LR = "1.5e-4"}
Run "sp160" $p160 @("color_refine.py", "train", "tag=_s160sp")
$p224 = $p160.Clone(); $p224["QR_S"] = "224"
Run "sp224" $p224 @("color_refine.py", "train", "tag=_s224sp")
Run "SP5rT4" @{QR_APPLY_TTA = "4"} @("color_refine.py", "apply", "tags=_sp,_s160sp,_s192sp,_s224sp,_s256sp", "residual=2", "out=submission_TC_colqSP5rT4.json")
Note "RES QUEUE DONE"
