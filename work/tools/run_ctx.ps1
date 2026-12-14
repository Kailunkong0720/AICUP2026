# Re-test hi-res crop (96x144) and 30% margin with the current best gray recipe (ConvNeXt-22k, lr 1e-4, blur+shift aug).
# Earlier verdicts on these were invalid: gray_val.py scored every model on the default 64x96 crops (fixed 10/22).
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [ctx] " + $m) }
Log "start"
$env:HOTSPOT_AUG = "blur,shift"
$runs = @(@("sw_hrlr1aug", "crop=96x144"), @("sw_m30lr1aug", "margin=0.3"))
foreach ($r in $runs) {
    foreach ($k in 0, 1, 2) {
        foreach ($s in 0, 1) {
            $n = "of" + $k + "_" + $r[0] + "_s" + $s
            if (Test-Path ("runs\hotspot_cls_" + $n + ".pt")) { continue }
            Log ("train " + $n)
            & $py hotspot_cls.py train fold=$k seed=$s name=$n "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=1e-4 $r[1] *> ("train_cls_" + $n + ".log")
        }
    }
}
Remove-Item Env:\HOTSPOT_AUG
$base = "sw_lr1aug_s0+sw_lr1aug_s1+sw_cslr1_s0+sw_cslr1_s1"
& $py gray_val.py "sw_lr1aug_s0+sw_lr1aug_s1" "sw_hrlr1aug_s0+sw_hrlr1aug_s1" "sw_m30lr1aug_s0+sw_m30lr1aug_s1" $base ($base + "+sw_hrlr1aug_s0+sw_hrlr1aug_s1") ($base + "+sw_m30lr1aug_s0+sw_m30lr1aug_s1") *> gray_val_ctx.log
Log "done"
