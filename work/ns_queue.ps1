# 11/12 research plan, GPU part.
# (1) Noisy Student: same round-1 self-training recipe as the adopted students, plus stochastic depth in the student
#     (QR_DROP_PATH=0.2; the only change). EO 128 _spn (vs _sp), IR 128 _spn (vs IR _sp). Same pseudo-labels as the adopted students.
# (2) IR 256 px student _s256sp (resolution diversity was the main ensemble gain on EO; the IR 256 teacher was unstable at lr 3e-4,
#     so lr 1.5e-4 + clip 1). Waits for >= 11 GB free VRAM (the chess project shares the GPU; Windows would spill VRAM otherwise).
# (3) Real-pipeline held-out val of every variant against the adopted ensembles (EO .9803, IR .9766).
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
$prog = "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function WaitFree($gb) { while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt $gb) { Start-Sleep -Seconds 60 } }
function WaitVram($mb) { while ($true) { $u = [int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) | Select-Object -First 1); if ((16303 - $u) -ge $mb) { break }; Start-Sleep -Seconds 120 } }
function Step($name, $log, [scriptblock]$cmd) { WaitFree 12; Note "START $name"; & $cmd *> $log; Note "END   $name exit=$LASTEXITCODE" }
function CleanEnv { foreach ($v in "QR_PSEUDO", "QR_PSEUDO_VAL", "QR_S", "QR_LR", "QR_CLIP", "QR_APPLY_TTA", "QR_DROP_PATH", "QR_GROUPS", "CUDA_VISIBLE_DEVICES") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue } }

CleanEnv
Note "NS queue started"
# ---- (1) Noisy Student 128 students
$env:QR_DROP_PATH = "0.2"; $env:QR_CLIP = "1.0"
$env:QR_PSEUDO = "FINAL_submission_colqSP5sol.json"; $env:QR_PSEUDO_VAL = "pseudo_val_EO.json"      # same as EO _sp (lr 3e-4)
Step "EO spn128" "day_eospn128.log" { & $py quad_refine.py train mod=EO tag=_spn }
$env:QR_PSEUDO = "FINAL_submission_EOsp.json"; $env:QR_PSEUDO_VAL = "pseudo_val_IR.json"; $env:QR_LR = "1.5e-4"   # same as IR _sp
Step "IR spn128" "day_irspn128.log" { & $py quad_refine.py train mod=IR tag=_spn }
CleanEnv
Step "NS val" "ns_val.log" {
    "=== EO _spn alone (vs _sp it1 .9798)"; & $py quad_refine.py val mod=EO tag=_spn its=1 scales=1.0
    "=== EO _spn + _s192sp + _s256sp (read ens; adopted .9803)"; & $py quad_refine.py val mod=EO tag=_spn "tag2=_s192sp+_s256sp" its=1 scales=1.0
    "=== IR _spn alone (vs _sp it1 .9752)"; & $py quad_refine.py val mod=IR tag=_spn its=1 scales=1.0
    "=== IR _spn + _s192sp (read ens; adopted .9766)"; & $py quad_refine.py val mod=IR tag=_spn tag2=_s192sp its=1 scales=1.0
}
Note "NS VAL DONE"

# ---- (2) IR 256 student
WaitVram 11000
$env:QR_S = "256"; $env:QR_LR = "1.5e-4"; $env:QR_CLIP = "1.0"
$env:QR_PSEUDO = "FINAL_submission_EOsp.json"; $env:QR_PSEUDO_VAL = "pseudo_val_IR.json"
Step "IR sp256" "day_irsp256.log" { & $py quad_refine.py train mod=IR tag=_s256sp }
CleanEnv
Step "IR256 val" "ir256_val.log" {
    "=== IR _s256sp alone"; & $py quad_refine.py val mod=IR tag=_s256sp its=1 scales=1.0
    "=== IR _sp + _s192sp + _s256sp (read ens; adopted 2-model .9766)"; & $py quad_refine.py val mod=IR tag=_sp "tag2=_s192sp+_s256sp" its=1 scales=1.0
}
Note "NS QUEUE DONE"
