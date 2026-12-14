# Queue of 11/7, started at the user's request after RGB training began. One GPU job at a time; never touches other projects' processes.
# Logs: work\day_<name>.log  Progress: work\day_progress.txt
# Order: early RGB 128+192 candidate (runs during 256 training) -> different backbones -> self-training on real color.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = Join-Path $PSScriptRoot "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function FreeGB { (Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB }
function WaitFree($gb) { while ((FreeGB) -lt $gb) { Start-Sleep -Seconds 60 } }
function WaitTrain {
    # wait until no color_refine training is running (the RGB job and this queue's own training)
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'color_refine\.py.* (train|val|apply)' }) { Start-Sleep -Seconds 60 }
}
function Run($name, $envs, [string[]]$pyArgs) {
    foreach ($k in $envs.Keys) { Set-Item "Env:$k" $envs[$k] }
    Note "START $name : $($pyArgs -join ' ')"
    & $py @pyArgs *> (Join-Path $PSScriptRoot "day_$name.log")
    Note "END   $name exit=$LASTEXITCODE"
    foreach ($k in $envs.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
}
Note "queue started"

# --- early RGB signal: as soon as the 192 RGB model is finished, build a 128+192 candidate while 256 trains
while (-not ((Test-Path "night_rgb192.log") -and ((Get-Content "night_rgb192.log" -Raw -Encoding UTF8) -match "\.pt"))) { Start-Sleep -Seconds 60 }
# commit memory is tight while 256 trains and another project runs, so this step uses the CPU (slower, about 2 GB less commit)
WaitFree 4
Run "RGB2" @{CUDA_VISIBLE_DEVICES = "-1"} @("color_refine.py", "apply", "tags=_rgb,_s192rgb", "residual=2", "out=submission_TC_colqRGB2.json")

# --- after the RGB job is completely finished
$deadline = (Get-Date).AddHours(10)
while (-not (Test-Path (Join-Path $root "submission_TC_colqMix6.json")) -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 60 }
Start-Sleep -Seconds 30
WaitTrain

# --- different backbones at 192 (ensembles have gained from diversity before)
WaitFree 12
Run "ev2" @{QR_S = "192"; QR_LR = "1.5e-4"} @("color_refine.py", "train", "tag=_s192ev2")
WaitFree 12
Run "caf" @{QR_S = "192"; QR_LR = "1.5e-4"} @("color_refine.py", "train", "tag=_s192caf")
WaitFree 9
Run "BB" @{} @("color_refine.py", "apply", "tags=,_s192,_s256,_s192ev2,_s192caf", "residual=2", "out=submission_TC_colqBB.json")
WaitFree 9
Run "BBval" @{} @("color_refine.py", "val", "tags=,_s192,_s256,_s192ev2,_s192caf")

# --- self-training on real color frames, pseudo-labels from the LB-verified S3 outlines, no gray-line simulation
$pseudo = @{QR_PSEUDO = "FINAL_submission_colqS3.json"; QR_PSEUDO_SHIFT = "-0.473,-0.545"}
WaitFree 12
Run "sp128" $pseudo @("color_refine.py", "train", "tag=_sp")
WaitFree 12
$p192 = $pseudo.Clone(); $p192["QR_S"] = "192"
Run "sp192" $p192 @("color_refine.py", "train", "tag=_s192sp")
WaitFree 9
Run "SP" @{} @("color_refine.py", "apply", "tags=_sp,_s192sp", "residual=2", "out=submission_TC_colqSP.json")
Note "QUEUE DONE"
