# 11/13 night: weight averaging for the gray hotspot classifier (RARE-VISION MINDH Lab EMA 0.999; NTIRE 2026 SiGMoid EMA, YuFans SWA).
# Gray recipe sw_lr1aug (ConvNeXt-22k, lr 1e-4, blur+shift), 3 held-out folds x 2 seeds. HOTSPOT_EMA=0.998 trains the normal model
# (tag lsxema = same-run baseline) and also saves EMA (lsxemaE) and SWA of the last 4 epochs (lsxemaW).
# Adopt rule (fixed before results): mean F1 >= plain + 0.01 AND close-up fold 1 not worse; otherwise closed.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
$prog = "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function WaitFree($gb) { while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt $gb) { Start-Sleep -Seconds 60 } }
Note "START gray EMA queue"
$env:HOTSPOT_AUG = "blur,shift"; $env:HOTSPOT_EMA = "0.998"
foreach ($k in 0, 1, 2) {
    foreach ($s in 0, 1) {
        $n = "of" + $k + "_lsxema_s" + $s
        if (Test-Path ("runs\hotspot_cls_" + $n + ".pt")) { continue }
        WaitFree 8
        & $py hotspot_cls.py train fold=$k seed=$s name=$n "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=1e-4 *> ("train_cls_" + $n + ".log")
    }
}
Remove-Item Env:\HOTSPOT_AUG; Remove-Item Env:\HOTSPOT_EMA
& $py gray_val.py "sw_lr1aug_s0+sw_lr1aug_s1" "lsxbce_s0+lsxbce_s1" "lsxema_s0+lsxema_s1" "lsxemaE_s0+lsxemaE_s1" "lsxemaW_s0+lsxemaW_s1" *> gray_val_ema.log
Note "END   gray EMA queue"
Note "GRAY EMA DONE"
