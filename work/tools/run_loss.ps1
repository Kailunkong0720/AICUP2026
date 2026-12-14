# 11/10: loss functions for imbalanced hotspot classification, on the gray recipe sw_lr1aug (ConvNeXt-22k, lr 1e-4, blur+shift).
# bce (retrained with today's code as the fair baseline), focal, asl (asymmetric loss), poly (Poly-1), ls (label smoothing); 3 folds x 2 seeds each.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
$prog = "day_progress.txt"
function Note($s) { "$(Get-Date -Format 'MM-dd HH:mm')  $s" | Out-File $prog -Append -Encoding utf8 }
function WaitFree($gb) { while (((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB) -lt $gb) { Start-Sleep -Seconds 60 } }
Note "loss queue started"
$env:HOTSPOT_AUG = "blur,shift"
foreach ($l in "bce", "focal", "asl", "poly", "ls") {
    $env:HOTSPOT_LOSS = $l
    foreach ($k in 0, 1, 2) {
        foreach ($s in 0, 1) {
            $n = "of" + $k + "_lsx" + $l + "_s" + $s
            if (Test-Path ("runs\hotspot_cls_" + $n + ".pt")) { continue }
            WaitFree 8
            & $py hotspot_cls.py train fold=$k seed=$s name=$n "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=1e-4 *> ("train_cls_" + $n + ".log")
        }
    }
    Note "loss $l trained"
}
Remove-Item Env:\HOTSPOT_AUG; Remove-Item Env:\HOTSPOT_LOSS
$cfg = @("sw_lr1aug_s0+sw_lr1aug_s1")
foreach ($l in "bce", "focal", "asl", "poly", "ls") { $cfg += ("lsx" + $l + "_s0+lsx" + $l + "_s1") }
& $py gray_val.py @cfg *> gray_val_loss.log
Note "LOSS QUEUE DONE"
