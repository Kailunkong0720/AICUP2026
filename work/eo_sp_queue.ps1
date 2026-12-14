# 11/11: EO 4-corner refiner self-training (the color round-1 recipe moved to EO), with overfitting checks.
# Teacher = current EO refiners (',_s192,_s256'), whose outputs are already in the final file.
# Student = same architecture trained on train GT + test EO pseudo-labels (final file, non-crack 4-pt quads)
#           + held-out val images pseudo-labelled by the teacher (images only; GT used only for scoring).
# Stage A: identity check of the EO candidate chain, 128 student, 128 student without G04 GT (unseen-site check), val.
# Stage B: 192 / 256 students (lr 1.5e-4, clip 1), ensemble val, candidate submission_TC_EOsp.json (only EO differs from the final).
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function WaitFree($gb) { while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt $gb) { Start-Sleep -Seconds 60 } }
function Step($name, $log, [scriptblock]$cmd) { WaitFree 16; Note "START $name"; & $cmd *> $log; Note "END   $name exit=$LASTEXITCODE" }
function CleanEnv { foreach ($v in "QR_PSEUDO", "QR_PSEUDO_VAL", "QR_S", "QR_LR", "QR_CLIP", "QR_APPLY_TTA", "CUDA_VISIBLE_DEVICES") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue } }

while (-not ((Get-Content $prog -Raw -Encoding UTF8) -match 'VERIFY SP5SOL DONE')) { Start-Sleep -Seconds 120 }
while (-not ((Test-Path pseudo_val_EO.json) -and (Test-Path pseudo_val_EO_xG04.json))) { Start-Sleep -Seconds 60 }
CleanEnv
Note "EO SP queue started"

# ---- identity check: the EO tail of the chain (close_repair test_eo -> eo_frag on CPU) rebuilt from regrid_all and swapped
#      into the final must give the final byte-identically; otherwise the candidate chain is wrong.
Step "EO chain identity" "day_eosp_ident.log" {
    & $py close_repair.py test_eo base=FINAL_submission_regrid_all.json out=submission_TC_eoident_rep.json holes=1
    $env:CUDA_VISIBLE_DEVICES = "-1"
    & $py eo_frag.py test base=submission_TC_eoident_rep.json out=submission_TC_eoident_frag.json
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    & $py gray_swap.py base=FINAL_submission_colqSP5sol.json gray=submission_TC_eoident_frag.json out=submission_TC_eoident.json part=eo
    "final  " + (Get-FileHash ..\FINAL_submission_colqSP5sol.json -Algorithm SHA256).Hash
    "ident  " + (Get-FileHash ..\submission_TC_eoident.json -Algorithm SHA256).Hash
}

# ---- 128 student (production) and 128 student without G04 GT (unseen-site check)
$env:QR_PSEUDO = "FINAL_submission_colqSP5sol.json"; $env:QR_CLIP = "1.0"
$env:QR_PSEUDO_VAL = "pseudo_val_EO.json"
Step "eosp128" "day_eosp128.log" { & $py quad_refine.py train mod=EO tag=_sp }
$env:QR_PSEUDO_VAL = "pseudo_val_EO_xG04.json"
Step "eospxG04" "day_eospxG04.log" { & $py quad_refine.py train mod=EO tag=_spxG04 excl=G04 }
CleanEnv
Step "eosp val128" "eo_sp_val128.log" {
    "=== teacher 128 (all GT)"; & $py quad_refine.py val mod=EO tag= its=1 scales=1.0
    "=== student 128 _sp"; & $py quad_refine.py val mod=EO tag=_sp its=1 scales=1.0
    "=== teacher 128 without G04 GT (_xG04): read grp_G04"; & $py quad_refine.py val mod=EO tag=_xG04 its=1 scales=1.0
    "=== student 128 without G04 GT (_spxG04): read grp_G04"; & $py quad_refine.py val mod=EO tag=_spxG04 its=1 scales=1.0
}
Note "EO SP STAGE A DONE"

# ---- 192 / 256 students
$env:QR_PSEUDO = "FINAL_submission_colqSP5sol.json"; $env:QR_PSEUDO_VAL = "pseudo_val_EO.json"
$env:QR_LR = "1.5e-4"; $env:QR_CLIP = "1.0"
$env:QR_S = "192"; Step "eosp192" "day_eosp192.log" { & $py quad_refine.py train mod=EO tag=_s192sp }
$env:QR_S = "256"; Step "eosp256" "day_eosp256.log" { & $py quad_refine.py train mod=EO tag=_s256sp }
CleanEnv
Step "eosp val ens" "eo_sp_valens.log" {
    "=== teacher ensemble 128+192+256 (read ens)"; & $py quad_refine.py val mod=EO tag= tag2=_s192+_s256 its=1 scales=1.0
    "=== student ensemble 128+192+256 (read ens)"; & $py quad_refine.py val mod=EO tag=_sp tag2=_s192sp+_s256sp its=1 scales=1.0
}

# ---- candidate: same chain as the final, only the EO refiners in quad_apply replaced; then swap EO into the final
Step "EOsp candidate" "day_eosp_cand.log" {
    & $py quad_apply.py base=submission_TC_quadENS_IR.json out=submission_TC_quadEOsp.json mods=EO gate=1.0 eo=_sp,_s192sp,_s256sp
    & $py dense_regrid.py test base=submission_TC_quadEOsp.json out=submission_TC_regridEOsp.json kinds=dense,close,EO
    & $py close_repair.py test_eo base=submission_TC_regridEOsp.json out=submission_TC_eorepEOsp.json holes=1
    $env:CUDA_VISIBLE_DEVICES = "-1"
    & $py eo_frag.py test base=submission_TC_eorepEOsp.json out=submission_TC_eofragEOsp.json
    Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    & $py gray_swap.py base=FINAL_submission_colqSP5sol.json gray=submission_TC_eofragEOsp.json out=submission_TC_EOsp.json part=eo
}
Note "EO SP QUEUE DONE"
