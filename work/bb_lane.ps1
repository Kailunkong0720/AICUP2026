# 11/13: backbone-diversity students for the 4-corner refiners (one lane = one backbone; two lanes run in parallel).
# Same round-1 self-training recipe and pseudo-labels as the adopted students (teacher outputs, not student outputs),
# only the backbone differs (quad_refine.arch_of: tag contains "caf" -> CAFormer-S18, "ev2" -> EfficientNetV2-S).
# lr 1.5e-4 + clip 1 for both (new archs; IR always used this). 128 px crops.
# Order: EO main -> EO without G04 GT (unseen-site check) -> IR main -> IR without G04 GT.
param([string]$bb)
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function WaitFree($gb) { while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt $gb) { Start-Sleep -Seconds 60 } }
function Step($name, $log, [scriptblock]$cmd) { WaitFree 12; Note "START $name"; & $cmd *> $log; Note "END   $name exit=$LASTEXITCODE" }
function CleanEnv { foreach ($v in "QR_PSEUDO", "QR_PSEUDO_VAL", "QR_S", "QR_LR", "QR_CLIP", "QR_APPLY_TTA", "QR_DROP_PATH", "QR_GROUPS", "QR_TTA", "CUDA_VISIBLE_DEVICES") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue } }

CleanEnv
Note "BB lane $bb started"
$env:QR_LR = "1.5e-4"; $env:QR_CLIP = "1.0"
# ---- EO (pseudo = the teacher outputs used by the adopted EO students)
$env:QR_PSEUDO = "FINAL_submission_colqSP5sol.json"
$env:QR_PSEUDO_VAL = "pseudo_val_EO.json"
Step "EO ${bb}sp" "day_eo${bb}sp.log" { & $py quad_refine.py train mod=EO "tag=_${bb}sp" }
$env:QR_PSEUDO_VAL = "pseudo_val_EO_xG04.json"
Step "EO ${bb}spxG04" "day_eo${bb}spxG04.log" { & $py quad_refine.py train mod=EO "tag=_${bb}spxG04" "excl=G04" }
Note "BB EO $bb DONE"
# ---- IR (pseudo = the teacher outputs used by the adopted IR students; color IR test images skipped inside quad_refine)
$env:QR_PSEUDO = "FINAL_submission_EOsp.json"
$env:QR_PSEUDO_VAL = "pseudo_val_IR.json"
Step "IR ${bb}sp" "day_ir${bb}sp.log" { & $py quad_refine.py train mod=IR "tag=_${bb}sp" }
$env:QR_PSEUDO_VAL = "pseudo_val_IR_xG04.json"
Step "IR ${bb}spxG04" "day_ir${bb}spxG04.log" { & $py quad_refine.py train mod=IR "tag=_${bb}spxG04" "excl=G04" }
CleanEnv
Note "BB IR $bb DONE"
