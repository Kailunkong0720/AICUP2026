# 11/13 night: SGCR-style students (idea from RDNet-SGCR, LoViF 2026 @ ECCV: frozen DINOv2 semantic features
# injected through a zero-initialized adapter). quad_refine.Net(sem=True) when the tag contains "dino":
# ConvNeXt-Tiny refiner + frozen local models/dinov2-base patch features -> zero-init 1x1 conv -> added to the stride-4 fusion.
# Same round-1 self-training recipe, pseudo-labels and lr as the backbone lanes (bb_lane.ps1), 128 px crops.
# QR_EMA=0.999 also saves <tag>ema.pt (per-step EMA) and <tag>swa.pt (mean of the last 1/3 epochs); the main model is unchanged.
# Adopt rule (fixed before results, same as bb): ens gain >= +0.0003 ALL, no group worse, unseen G04 ens >= ConvNeXt student alone.
param([string]$mod)
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function WaitFree($gb) { while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt $gb) { Start-Sleep -Seconds 60 } }
function WaitVram($mb) { while ([int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) | Select-Object -First 1) -gt $mb) { Start-Sleep -Seconds 60 } }
function WaitNote($pat) { while (-not ((Get-Content $prog -Raw -Encoding UTF8) -match $pat)) { Start-Sleep -Seconds 120 } }
function Step($name, $log, [scriptblock]$cmd) { WaitFree 18; WaitVram 9000; Note "START $name"; & $cmd *> $log; Note "END   $name exit=$LASTEXITCODE" }
function CleanEnv { foreach ($v in "QR_PSEUDO", "QR_PSEUDO_VAL", "QR_S", "QR_LR", "QR_CLIP", "QR_APPLY_TTA", "QR_DROP_PATH", "QR_GROUPS", "QR_TTA", "QR_FUSE", "QR_EMA", "CUDA_VISIBLE_DEVICES") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue } }

CleanEnv
if ($mod -eq "EO") {
    WaitNote 'BB EO VAL DONE'
    Note "SGCR lane EO started"
    $env:QR_LR = "1.5e-4"; $env:QR_CLIP = "1.0"; $env:QR_EMA = "0.999"
    $env:QR_PSEUDO = "FINAL_submission_colqSP5sol.json"
    $env:QR_PSEUDO_VAL = "pseudo_val_EO.json"
    Step "EO dinosp" "day_eodinosp.log" { & $py quad_refine.py train mod=EO tag=_dinosp }
    $env:QR_PSEUDO_VAL = "pseudo_val_EO_xG04.json"
    Step "EO dinospxG04" "day_eodinospxG04.log" { & $py quad_refine.py train mod=EO tag=_dinospxG04 excl=G04 }
} else {
    WaitNote 'BB QUEUE DONE'
    Note "SGCR lane IR started"
    $env:QR_LR = "1.5e-4"; $env:QR_CLIP = "1.0"; $env:QR_EMA = "0.999"
    $env:QR_PSEUDO = "FINAL_submission_EOsp.json"
    $env:QR_PSEUDO_VAL = "pseudo_val_IR.json"
    Step "IR dinosp" "day_irdinosp.log" { & $py quad_refine.py train mod=IR tag=_dinosp }
    $env:QR_PSEUDO_VAL = "pseudo_val_IR_xG04.json"
    Step "IR dinospxG04" "day_irdinospxG04.log" { & $py quad_refine.py train mod=IR tag=_dinospxG04 excl=G04 }
}
CleanEnv
Note "SGCR $mod DONE"
