# 11/13: real-pipeline held-out val of the backbone-diversity students (waits for both lanes of bb_lane.ps1).
# Adopt rule (decided before seeing results): ensemble gain >= +0.0003 on ALL, no group worse,
# and on the unseen site (G04, models trained without G04 GT) ensemble(ConvNeXt student + new) >= ConvNeXt student alone.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function Step($name, $log, [scriptblock]$cmd) { Note "START $name"; & $cmd *> $log; Note "END   $name exit=$LASTEXITCODE" }
function WaitNote($pat) { while (-not ((Get-Content $prog -Raw -Encoding UTF8) -match $pat)) { Start-Sleep -Seconds 120 } }
foreach ($v in "QR_PSEUDO", "QR_PSEUDO_VAL", "QR_S", "QR_LR", "QR_CLIP", "QR_APPLY_TTA", "QR_DROP_PATH", "QR_GROUPS", "QR_TTA", "CUDA_VISIBLE_DEVICES") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }

WaitNote 'BB EO caf DONE'; WaitNote 'BB EO ev2 DONE'
Step "BB EO val" "bb_eo_val.log" {
    "=== EO _cafsp alone (ConvNeXt _sp it1 .9798)"; & $py quad_refine.py val mod=EO tag=_cafsp its=1 scales=1.0
    "=== EO _ev2sp alone"; & $py quad_refine.py val mod=EO tag=_ev2sp its=1 scales=1.0
    "=== EO _sp + _s192sp + _s256sp (adopted, read ens; .9803)"; & $py quad_refine.py val mod=EO tag=_sp "tag2=_s192sp+_s256sp" its=1 scales=1.0
    "=== EO _sp + _s192sp + _s256sp + _cafsp (read ens)"; & $py quad_refine.py val mod=EO tag=_sp "tag2=_s192sp+_s256sp+_cafsp" its=1 scales=1.0
    "=== EO _sp + _s192sp + _s256sp + _ev2sp (read ens)"; & $py quad_refine.py val mod=EO tag=_sp "tag2=_s192sp+_s256sp+_ev2sp" its=1 scales=1.0
    "=== EO 3 + _cafsp + _ev2sp (read ens)"; & $py quad_refine.py val mod=EO tag=_sp "tag2=_s192sp+_s256sp+_cafsp+_ev2sp" its=1 scales=1.0
    "=== unseen G04: _spxG04b alone (read grp_G04; .9907)"; & $py quad_refine.py val mod=EO tag=_spxG04b its=1 scales=1.0
    "=== unseen G04: _spxG04b + _cafspxG04 (read ens grp_G04)"; & $py quad_refine.py val mod=EO tag=_spxG04b tag2=_cafspxG04 its=1 scales=1.0
    "=== unseen G04: _spxG04b + _ev2spxG04 (read ens grp_G04)"; & $py quad_refine.py val mod=EO tag=_spxG04b tag2=_ev2spxG04 its=1 scales=1.0
}
Note "BB EO VAL DONE"

WaitNote 'BB IR caf DONE'; WaitNote 'BB IR ev2 DONE'
Step "BB IR val" "bb_ir_val.log" {
    "=== IR _cafsp alone (ConvNeXt _sp it1 .9752)"; & $py quad_refine.py val mod=IR tag=_cafsp its=1 scales=1.0
    "=== IR _ev2sp alone"; & $py quad_refine.py val mod=IR tag=_ev2sp its=1 scales=1.0
    "=== IR _sp + _s192sp + _s256sp (adopted, read ens; .9769)"; & $py quad_refine.py val mod=IR tag=_sp "tag2=_s192sp+_s256sp" its=1 scales=1.0
    "=== IR 3 + _cafsp (read ens)"; & $py quad_refine.py val mod=IR tag=_sp "tag2=_s192sp+_s256sp+_cafsp" its=1 scales=1.0
    "=== IR 3 + _ev2sp (read ens)"; & $py quad_refine.py val mod=IR tag=_sp "tag2=_s192sp+_s256sp+_ev2sp" its=1 scales=1.0
    "=== IR 3 + _cafsp + _ev2sp (read ens)"; & $py quad_refine.py val mod=IR tag=_sp "tag2=_s192sp+_s256sp+_cafsp+_ev2sp" its=1 scales=1.0
    "=== unseen G04: IR _spxG04 alone (read grp_G04; .9840)"; & $py quad_refine.py val mod=IR tag=_spxG04 its=1 scales=1.0
    "=== unseen G04: IR _spxG04 + _cafspxG04"; & $py quad_refine.py val mod=IR tag=_spxG04 tag2=_cafspxG04 its=1 scales=1.0
    "=== unseen G04: IR _spxG04 + _ev2spxG04"; & $py quad_refine.py val mod=IR tag=_spxG04 tag2=_ev2spxG04 its=1 scales=1.0
}
Note "BB QUEUE DONE"
