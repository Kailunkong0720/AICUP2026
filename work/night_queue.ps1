# Overnight queue (started by the user's request): waits until 23:00, then runs one GPU job at a time so memory stays safe.
# Each step logs to work\night_<name>.log; a failed step does not stop the queue. Progress: work\night_progress.txt
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = Join-Path $PSScriptRoot "night_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }

$start = (Get-Date).Date.AddHours(23)
if ((Get-Date).Hour -lt 12) { $start = (Get-Date).Date }     # started after midnight: run now
Note "queue armed, start at $start"
while ((Get-Date) -lt $start) { Start-Sleep -Seconds 30 }

function WaitReady($gb) {
    # wait for this project's earlier color jobs to end and for enough commit memory (never touches other projects' processes)
    for ($i = 0; $i -lt 180; $i++) {
        $busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'color_seg\.py|color_refine\.py' }
        $free = (Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB
        if (-not $busy -and $free -ge $gb) { return }
        Start-Sleep -Seconds 60
    }
    Note "WaitReady gave up after 3 hours, continuing"
}
function Step($name, $envs, [string[]]$pyArgs) {
    WaitReady 12
    foreach ($k in $envs.Keys) { Set-Item "Env:$k" $envs[$k] }
    Note "START $name : $($pyArgs -join ' ')"
    & $py @pyArgs *> (Join-Path $PSScriptRoot "night_$name.log")
    Note "END   $name exit=$LASTEXITCODE"
    foreach ($k in $envs.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
}

# --- cheap candidates from existing models
Step "S3T" @{QR_APPLY_TTA = "1"} @("color_refine.py", "apply", "tags=,_s192,_s256", "residual=2", "out=submission_TC_colqS3T.json")
Step "S3L" @{} @("color_refine.py", "apply", "tags=,_s192,_s256", "residual=2", "lam=1.25", "out=submission_TC_colqS3L.json")
Step "S3I" @{} @("color_refine.py", "apply", "tags=,_s192,_s256", "residual=2", "it=2", "out=submission_TC_colqS3I.json")
Step "S3D" @{} @("color_refine.py", "apply", "tags=,_sd1,_s192,_s192sd1,_s256", "residual=2", "out=submission_TC_colqS3D.json")
Step "segval" @{} @("color_seg.py", "val")

# --- gray-line simulation (real color has many gray lines instead of black gaps)
Step "g128" @{QR_SIM2 = "0.7"} @("color_refine.py", "train", "tag=_g")
Step "g192" @{QR_SIM2 = "0.7"; QR_S = "192"} @("color_refine.py", "train", "tag=_s192g")
Step "g256" @{QR_SIM2 = "0.7"; QR_S = "256"} @("color_refine.py", "train", "tag=_s256g")
Step "gval_black" @{} @("color_refine.py", "val", "tags=_g,_s192g,_s256g")
Step "gval_gray_new" @{QR_SIM2_VAL = "1"} @("color_refine.py", "val", "tags=_g,_s192g,_s256g")
Step "gval_gray_old" @{QR_SIM2_VAL = "1"} @("color_refine.py", "val", "tags=,_s192,_s256")
Step "G3" @{} @("color_refine.py", "apply", "tags=_g,_s192g,_s256g", "residual=2", "out=submission_TC_colqG3.json")
Step "G6" @{} @("color_refine.py", "apply", "tags=,_s192,_s256,_g,_s192g,_s256g", "residual=2", "out=submission_TC_colqG6.json")

# --- segmentation-based outlines (different principle from corner regression)
Step "seg192" @{QR_S = "192"} @("color_seg.py", "train", "tag=_s192", "bs=32")
Step "U" @{} @("color_seg.py", "apply", "tag=,_s192", "out=submission_TC_colqU.json")
Step "UB" @{} @("color_seg.py", "apply", "tag=,_s192", "blend=_,_s192,_s256", "out=submission_TC_colqUB.json")

# --- self-training on real color with the leaderboard-proven outlines as pseudo-labels
Step "gp128" @{QR_SIM2 = "0.7"; QR_PSEUDO = "FINAL_submission_colqS3.json"; QR_PSEUDO_SHIFT = "-0.473,-0.545"} @("color_refine.py", "train", "tag=_gp")
Step "gp192" @{QR_SIM2 = "0.7"; QR_PSEUDO = "FINAL_submission_colqS3.json"; QR_PSEUDO_SHIFT = "-0.473,-0.545"; QR_S = "192"} @("color_refine.py", "train", "tag=_s192gp")
Step "GP" @{} @("color_refine.py", "apply", "tags=_gp,_s192gp", "residual=2", "out=submission_TC_colqGP.json")

# --- one more resolution
Step "s320" @{QR_S = "320"} @("color_refine.py", "train", "tag=_s320", "bs=32")
Step "S4" @{} @("color_refine.py", "apply", "tags=,_s192,_s256,_s320", "residual=2", "out=submission_TC_colqS4.json")

# --- compare everything, then verify the package rebuilds the current final
WaitReady 8
Note "START summary"
$env:CUDA_VISIBLE_DEVICES = "-1"
& $py night_summary.py *> (Join-Path $PSScriptRoot "night_summary.log")
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
Note "END   summary exit=$LASTEXITCODE"
Note "START package"
Set-Location $root
& $py repro\make_package.py copy=D:\AICUP_repro_package *> (Join-Path $PSScriptRoot "make_package.log")
foreach ($old in "FINAL_submission_colqS.json", "FINAL_submission_colqS3.json") { Remove-Item -LiteralPath (Join-Path "D:\AICUP_repro_package\repro\expected" $old) -ErrorAction SilentlyContinue }
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "repro\verify_package.ps1") -Pkg "D:\AICUP_repro_package" -Py $py -Audit *> (Join-Path $PSScriptRoot "verify_audit.log")
Note "END   package exit=$LASTEXITCODE"
Note "QUEUE DONE"
