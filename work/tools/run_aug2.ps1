# New augmentations on the gray recipe sw_lr1aug (ConvNeXt-22k, lr 1e-4, blur+shift): zoom jitter (+-15%) and unsharp sharpening; 3 folds x 2 seeds each
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [aug2] " + $m) }
Log "start"
$runs = @(@("sw_lr1augz", "blur,shift,zoom"), @("sw_lr1augs", "blur,shift,sharp"))
foreach ($r in $runs) {
    $env:HOTSPOT_AUG = $r[1]
    foreach ($k in 0, 1, 2) {
        foreach ($s in 0, 1) {
            $n = "of" + $k + "_" + $r[0] + "_s" + $s
            if (Test-Path ("runs\hotspot_cls_" + $n + ".pt")) { continue }
            Log ("train " + $n)
            & $py hotspot_cls.py train fold=$k seed=$s name=$n "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=1e-4 *> ("train_cls_" + $n + ".log")
        }
    }
}
Remove-Item Env:\HOTSPOT_AUG
$b = "sw_cslr1_s0+sw_cslr1_s1"
& $py gray_val.py "sw_lr1aug_s0+sw_lr1aug_s1" "sw_lr1augz_s0+sw_lr1augz_s1" "sw_lr1augs_s0+sw_lr1augs_s1" ("sw_lr1aug_s0+sw_lr1aug_s1+" + $b) ("sw_lr1augz_s0+sw_lr1augz_s1+" + $b) ("sw_lr1augs_s0+sw_lr1augs_s1+" + $b) ("sw_lr1aug_s0+sw_lr1aug_s1+sw_lr1augz_s0+sw_lr1augz_s1+" + $b) ("sw_lr1aug_s0+sw_lr1aug_s1+sw_lr1augs_s0+sw_lr1augs_s1+" + $b) *> gray_val_aug2.log
Log "done"
