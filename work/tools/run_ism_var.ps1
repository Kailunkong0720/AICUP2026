# 11/19: InfraredSolarModules init variants that try to keep the close-up fold (G04, fold 1):
#   ismb50 = 50% ISM + 50% ImageNet backbone (weight interpolation), isme2 = ISM pretraining for 2 epochs only.
# Same gray recipe as sw_lr1aug (ConvNeXt-22k, lr 1e-4, blur+shift), 3 folds x 2 seeds, then gray_val. ASCII-only.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"; $env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
$env:HOTSPOT_AUG = "blur,shift"
$vars = @(@("ismb50", "runs\ism_blend50.pt"), @("isme2", "runs\ism_e2.pt"))
foreach ($v in $vars) {
    $env:HOTSPOT_INIT = $v[1]
    foreach ($k in 0, 1, 2) {
        foreach ($s in 0, 1) {
            $n = "of" + $k + "_" + $v[0] + "_s" + $s
            if (Test-Path ("runs\hotspot_cls_" + $n + ".pt")) { continue }
            & $py hotspot_cls.py train fold=$k seed=$s name=$n "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=1e-4 *> ("train_cls_" + $n + ".log")
        }
    }
}
Remove-Item Env:\HOTSPOT_AUG; Remove-Item Env:\HOTSPOT_INIT
$b = "sw_lr1aug_s0+sw_lr1aug_s1"
& $py gray_val.py $b "ism_s0+ism_s1" "ismb50_s0+ismb50_s1" "isme2_s0+isme2_s1" ($b + "+ismb50_s0+ismb50_s1") ($b + "+isme2_s0+isme2_s1") *> gray_val_ism_var.log
"ISM VAR DONE" | Out-File ism_var_done.txt
