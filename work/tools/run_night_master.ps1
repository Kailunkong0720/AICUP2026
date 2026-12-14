# Overnight master queue (10/19 -> 10/20). ASCII only.
#  1) wait for stage A (fold 1/2 base classifiers + gray_val)
#  2) Qwen3.8-27B: probe + pass 1 (after download)
#  3) classifier sweep: 8 configs x folds 0,1,2 x seeds 0,1 (gray validation)
#  4) Qwen3.8 pass 2 (flip) + average
#  5) night_auto.py: pick best gray setting, train all-data version if better, build candidates, write night_report.md
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " " + $m) }

Log "start; waiting for stage A"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_night_a.ps1" }) { Start-Sleep 60 }
Log "stage A done"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "download_vlm.ps1 Qwen/Qwen3.8" }) { Start-Sleep 60 }
Log "q38 download done; probe"
& $py vlm_probe.py model=q38 *> vlm_probe_q38.log
Log "q38 pass 1"
& $py vlm_hotspot.py test preds_test_tta.json model=q38 topk=3000 field=q38 out=preds_test_tta.json *> vlm_q38.log
Log "q38 pass 1 done (exit $LASTEXITCODE)"

$base = "arch=timm:convnext_tiny.fb_in22k_ft_in1k"
$sweeps = @(
    @("sw_lr1", "$base lr=1e-4", ""),
    @("sw_wd5", "$base lr=3e-4 wd=0.05", ""),
    @("sw_m30", "$base lr=3e-4 margin=0.3", ""),
    @("sw_hr", "$base lr=3e-4 crop=96x144", ""),
    @("sw_os16", "$base lr=3e-4", "OS16"),
    @("sw_os4", "$base lr=3e-4", "OS4"),
    @("sw_aug", "$base lr=3e-4", "AUG"),
    @("sw_csm30", "arch=convnext_small lr=3e-4 margin=0.3", "")
)
foreach ($sw in $sweeps) {
    $env:HOTSPOT_OVERSAMPLE = "8"; $env:HOTSPOT_AUG = ""
    if ($sw[2] -eq "OS16") { $env:HOTSPOT_OVERSAMPLE = "16" }
    if ($sw[2] -eq "OS4") { $env:HOTSPOT_OVERSAMPLE = "4" }
    if ($sw[2] -eq "AUG") { $env:HOTSPOT_AUG = "blur,shift" }
    foreach ($k in 0, 1, 2) {
        foreach ($s in 0, 1) {
            $name = "of" + $k + "_" + $sw[0] + "_s" + $s
            $a = @("hotspot_cls.py", "train", "fold=$k", "seed=$s", "name=$name") + $sw[1].Split(" ")
            & $py @a *> ("train_cls_" + $name + ".log")
        }
    }
    Log ("sweep " + $sw[0] + " done")
}
$env:HOTSPOT_OVERSAMPLE = "8"; $env:HOTSPOT_AUG = ""
& $py gray_val.py "r18" "c22_s0+c22_s1+cs_s0+cs_s1" "c22_s0+c22_s1" "sw_lr1_s0+sw_lr1_s1" "sw_wd5_s0+sw_wd5_s1" "sw_m30_s0+sw_m30_s1" "sw_hr_s0+sw_hr_s1" "sw_os16_s0+sw_os16_s1" "sw_os4_s0+sw_os4_s1" "sw_aug_s0+sw_aug_s1" "sw_csm30_s0+sw_csm30_s1" *> gray_val_sweep.log
Log "gray_val sweep done"

Log "q38 pass 2"
& $py vlm_hotspot.py test preds_test_tta.json model=q38 topk=3000 flip=1 field=q38_f out=preds_test_tta.json *>> vlm_q38.log
& $py avg_fields.py q38_avg=q38,q38_f *>> vlm_q38.log
Log "q38 pass 2 done"

& $py night_auto.py *> night_auto.log
Log "night_auto done (exit $LASTEXITCODE)"
