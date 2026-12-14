# 11/13 night: real-pipeline held-out val of the SGCR-style DINOv2 students + median fusion (LoViF 2026 the_last_token idea).
# QR_FUSE=median only adds the extra column "ensMed" (median of member corners) next to "ens" (mean); defaults unchanged.
# Adopt rule (fixed before results): ens gain >= +0.0003 on ALL, no group worse, unseen G04 ens >= ConvNeXt student alone.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function WaitFree($gb) { while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt $gb) { Start-Sleep -Seconds 60 } }
function Step($name, $log, [scriptblock]$cmd) { WaitFree 8; Note "START $name"; & $cmd *> $log; Note "END   $name exit=$LASTEXITCODE" }
function WaitNote($pat) { while (-not ((Get-Content $prog -Raw -Encoding UTF8) -match $pat)) { Start-Sleep -Seconds 120 } }
foreach ($v in "QR_PSEUDO", "QR_PSEUDO_VAL", "QR_S", "QR_LR", "QR_CLIP", "QR_APPLY_TTA", "QR_DROP_PATH", "QR_GROUPS", "QR_TTA", "CUDA_VISIBLE_DEVICES") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
$env:QR_FUSE = "median"

WaitNote 'SGCR EO DONE'
Step "SGCR EO val" "sgcr_eo_val.log" {
    "=== EO _dinosp alone (ConvNeXt _sp it1 .9798)"; & $py quad_refine.py val mod=EO tag=_dinosp its=1 scales=1.0
    "=== EO 3 sizes + _dinosp (read ens; 3-size .9803)"; & $py quad_refine.py val mod=EO tag=_sp "tag2=_s192sp+_s256sp+_dinosp" its=1 scales=1.0
    "=== EO _dinospema alone (EMA weights)"; & $py quad_refine.py val mod=EO tag=_dinospema its=1 scales=1.0
    "=== EO _dinospswa alone (SWA last 1/3)"; & $py quad_refine.py val mod=EO tag=_dinospswa its=1 scales=1.0
    "=== EO 3 sizes + _dinospema (read ens)"; & $py quad_refine.py val mod=EO tag=_sp "tag2=_s192sp+_s256sp+_dinospema" its=1 scales=1.0
    "=== EO _dinosp replaces _sp (read ens)"; & $py quad_refine.py val mod=EO tag=_dinosp "tag2=_s192sp+_s256sp" its=1 scales=1.0
    "=== EO 3 sizes (read ensMed = median fusion check)"; & $py quad_refine.py val mod=EO tag=_sp "tag2=_s192sp+_s256sp" its=1 scales=1.0
    "=== EO 3 + caf + ev2 + dino (read ens and ensMed)"; & $py quad_refine.py val mod=EO tag=_sp "tag2=_s192sp+_s256sp+_cafsp+_ev2sp+_dinosp" its=1 scales=1.0
    "=== unseen G04: _spxG04b + _dinospxG04 (read ens grp_G04; _spxG04b alone .9907)"; & $py quad_refine.py val mod=EO tag=_spxG04b tag2=_dinospxG04 its=1 scales=1.0
    "=== unseen G04: _dinospxG04 alone / ema / swa (read grp_G04)"; & $py quad_refine.py val mod=EO tag=_dinospxG04 tag2=_dinospxG04ema+_dinospxG04swa its=1 scales=1.0
    "=== unseen G04: _spxG04b + _dinospxG04ema (read ens grp_G04)"; & $py quad_refine.py val mod=EO tag=_spxG04b tag2=_dinospxG04ema its=1 scales=1.0
}
Note "SGCR EO VAL DONE"

WaitNote 'SGCR IR DONE'
Step "SGCR IR val" "sgcr_ir_val.log" {
    "=== IR _dinosp alone (ConvNeXt _sp it1 .9752)"; & $py quad_refine.py val mod=IR tag=_dinosp its=1 scales=1.0
    "=== IR 3 sizes + _dinosp (read ens; 3-size .9769)"; & $py quad_refine.py val mod=IR tag=_sp "tag2=_s192sp+_s256sp+_dinosp" its=1 scales=1.0
    "=== IR _dinospema alone (EMA weights)"; & $py quad_refine.py val mod=IR tag=_dinospema its=1 scales=1.0
    "=== IR _dinospswa alone (SWA last 1/3)"; & $py quad_refine.py val mod=IR tag=_dinospswa its=1 scales=1.0
    "=== IR 3 sizes + _dinospema (read ens)"; & $py quad_refine.py val mod=IR tag=_sp "tag2=_s192sp+_s256sp+_dinospema" its=1 scales=1.0
    "=== IR _dinosp replaces _sp (read ens)"; & $py quad_refine.py val mod=IR tag=_dinosp "tag2=_s192sp+_s256sp" its=1 scales=1.0
    "=== IR 3 sizes (read ensMed = median fusion check)"; & $py quad_refine.py val mod=IR tag=_sp "tag2=_s192sp+_s256sp" its=1 scales=1.0
    "=== IR 3 + caf + ev2 + dino (read ens and ensMed)"; & $py quad_refine.py val mod=IR tag=_sp "tag2=_s192sp+_s256sp+_cafsp+_ev2sp+_dinosp" its=1 scales=1.0
    "=== unseen G04: IR _spxG04 + _dinospxG04 (read ens grp_G04; _spxG04 alone .9840)"; & $py quad_refine.py val mod=IR tag=_spxG04 tag2=_dinospxG04 its=1 scales=1.0
    "=== unseen G04: IR _dinospxG04 alone / ema / swa (read grp_G04)"; & $py quad_refine.py val mod=IR tag=_dinospxG04 tag2=_dinospxG04ema+_dinospxG04swa its=1 scales=1.0
    "=== unseen G04: IR _spxG04 + _dinospxG04ema (read ens grp_G04)"; & $py quad_refine.py val mod=IR tag=_spxG04 tag2=_dinospxG04ema its=1 scales=1.0
}
Remove-Item Env:QR_FUSE -ErrorAction SilentlyContinue
Note "SGCR QUEUE DONE"
