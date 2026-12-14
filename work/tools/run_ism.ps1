# 11/21: gray hotspot recipe sw_lr1aug (ConvNeXt-22k, lr 1e-4, blur+shift) initialised from the InfraredSolarModules
# pretrained backbone (ism_pretrain.py -> runs/ism_convnext_tiny.pt); 3 folds x 2 seeds, then gray_val vs the baseline. ASCII-only.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
$env:HOTSPOT_AUG = "blur,shift"
$env:HOTSPOT_INIT = "runs\ism_convnext_tiny.pt"
foreach ($k in 0, 1, 2) {
    foreach ($s in 0, 1) {
        $n = "of" + $k + "_ism_s" + $s
        if (Test-Path ("runs\hotspot_cls_" + $n + ".pt")) { continue }
        & $py hotspot_cls.py train fold=$k seed=$s name=$n "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=1e-4 *> ("train_cls_" + $n + ".log")
    }
}
Remove-Item Env:\HOTSPOT_AUG; Remove-Item Env:\HOTSPOT_INIT
& $py gray_val.py "sw_lr1aug_s0+sw_lr1aug_s1" "ism_s0+ism_s1" "sw_lr1aug_s0+sw_lr1aug_s1+ism_s0+ism_s1" *> gray_val_ism.log
"ISM DONE" | Out-File ism_done.txt
