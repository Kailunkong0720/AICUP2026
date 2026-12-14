# 11/12: gray IR 4-corner refiner self-training = the EO recipe that won on the leaderboard (EOsp 0.8904442, solar +.00033, crack +.00033)
# moved to the gray IR refiners. Teacher = quad_IR 128 + 192 (',_s192'), whose outputs are the gray IR outlines of the final.
# Student = same architecture trained on train GT + gray IR test outlines of FINAL_submission_EOsp.json (color IR skipped)
#           + held-out val images pseudo-labelled by the teacher (images only; GT used only for scoring).
# Overfitting checks: per-epoch train/val L1; held-out real-pipeline val (ens) student >= teacher;
# unseen-site checks: no G04 GT (close site) and no G02 GT (dense site), student >= teacher _xG04 / _xG02 on that site.
# lr 1.5e-4 + clip 1 for every student (EO lesson: doubled data diverged at 3e-4).
# Candidate: only gray IR swapped into the final (gray_swap), after an identity check of the gray chain.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function WaitFree($gb) { while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt $gb) { Start-Sleep -Seconds 60 } }
function Step($name, $log, [scriptblock]$cmd) { WaitFree 16; Note "START $name"; & $cmd *> $log; Note "END   $name exit=$LASTEXITCODE" }
function CleanEnv { foreach ($v in "QR_PSEUDO", "QR_PSEUDO_VAL", "QR_S", "QR_LR", "QR_CLIP", "QR_APPLY_TTA", "CUDA_VISIBLE_DEVICES") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue } }

# the byte-identical package verify uses the GPU: do not share it
while (-not ((Get-Content $prog -Raw -Encoding UTF8) -match 'VERIFY EOSP DONE')) { Start-Sleep -Seconds 120 }
CleanEnv
Note "IR SP queue started"

# ---- identity check: the gray part of the final = dense_regrid of the gray IR refiner output; rebuilt from quadENS_IR and
#      swapped into the final it must give the final byte-identically (otherwise the candidate chain is wrong).
Step "IR chain identity" "day_irsp_ident.log" {
    & $py dense_regrid.py test base=submission_TC_quadENS_IR.json out=submission_TC_irident_regrid.json kinds=dense,close
    & $py gray_swap.py base=FINAL_submission_EOsp.json gray=submission_TC_irident_regrid.json out=submission_TC_irident.json
    "final  " + (Get-FileHash ..\FINAL_submission_EOsp.json -Algorithm SHA256).Hash
    "ident  " + (Get-FileHash ..\submission_TC_irident.json -Algorithm SHA256).Hash
}

# ---- students (production 128 / 192) and unseen-site students (128 without G04 GT / without G02 GT)
$env:QR_PSEUDO = "FINAL_submission_EOsp.json"; $env:QR_LR = "1.5e-4"; $env:QR_CLIP = "1.0"
$env:QR_PSEUDO_VAL = "pseudo_val_IR.json"
Step "irsp128" "day_irsp128.log" { & $py quad_refine.py train mod=IR tag=_sp }
$env:QR_S = "192"; Step "irsp192" "day_irsp192.log" { & $py quad_refine.py train mod=IR tag=_s192sp }
Remove-Item Env:QR_S -ErrorAction SilentlyContinue
$env:QR_PSEUDO_VAL = "pseudo_val_IR_xG04.json"
Step "irspxG04" "day_irspxG04.log" { & $py quad_refine.py train mod=IR tag=_spxG04 excl=G04 }
$env:QR_PSEUDO_VAL = "pseudo_val_IR_xG02.json"
Step "irspxG02" "day_irspxG02.log" { & $py quad_refine.py train mod=IR tag=_spxG02 excl=G02 }
CleanEnv

Step "irsp val" "ir_sp_val.log" {
    "=== teacher ensemble 128+192 (read ens)"; & $py quad_refine.py val mod=IR tag= tag2=_s192 its=1 scales=1.0
    "=== student ensemble 128+192 (read ens)"; & $py quad_refine.py val mod=IR tag=_sp tag2=_s192sp its=1 scales=1.0
    "=== teacher without G04 GT (_xG04): read grp_G04"; & $py quad_refine.py val mod=IR tag=_xG04 its=1 scales=1.0
    "=== student without G04 GT (_spxG04): read grp_G04"; & $py quad_refine.py val mod=IR tag=_spxG04 its=1 scales=1.0
    "=== teacher without G02 GT (_xG02): read grp_G02"; & $py quad_refine.py val mod=IR tag=_xG02 its=1 scales=1.0
    "=== student without G02 GT (_spxG02): read grp_G02"; & $py quad_refine.py val mod=IR tag=_spxG02 its=1 scales=1.0
}
Note "IR SP VAL DONE"

# ---- candidate: same gray chain as the final with the IR refiners replaced; only gray IR swapped into the final
Step "IRsp candidate" "day_irsp_cand.log" {
    & $py quad_apply.py base=FINAL_submission_ovfix.json out=submission_TC_quadIRsp.json mods=IR color=0 ir=_sp,_s192sp
    & $py dense_regrid.py test base=submission_TC_quadIRsp.json out=submission_TC_regridIRsp.json kinds=dense,close
    & $py gray_swap.py base=FINAL_submission_EOsp.json gray=submission_TC_regridIRsp.json out=submission_TC_IRsp.json
}
Note "IR SP QUEUE DONE"
