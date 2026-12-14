# Queue of 11/7 afternoon, started after the color-outline model route was judged saturated. One GPU job at a time; never touches other projects' processes.
# palette-DG with the realistic simulation, then self-training on real color. Logs: work\day_<name>.log  Progress: work\day_progress.txt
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
Note "pdg2 queue started"
Run "pdg2views" @{} @("train_pdg2.py", "views")
Run "pdg2xval" @{} @("train_pdg2.py", "xval", "excl=G04")
Note "PDG2 XVAL DONE"
Run "pdg2train" @{} @("train_pdg2.py", "train")
Run "pdg2score" @{} @("train_pdg2.py", "score")
Run "pdg2screen" @{} @("fs_eval.py", "fs=side_pdg2.json")
Note "PDG2 DONE"
$pseudo = @{QR_PSEUDO = "FINAL_submission_colqS3.json"; QR_PSEUDO_SHIFT = "-0.473,-0.545"}
Run "sp128" $pseudo @("color_refine.py", "train", "tag=_sp")
$p192 = $pseudo.Clone(); $p192["QR_S"] = "192"
Run "sp192" $p192 @("color_refine.py", "train", "tag=_s192sp")
Run "SP" @{} @("color_refine.py", "apply", "tags=_sp,_s192sp", "residual=2", "out=submission_TC_colqSP.json")
Note "QUEUE DONE"
