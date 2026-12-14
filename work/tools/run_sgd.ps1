# Paper idea (SGD more stable than Adam for small IR data): same config as sw_lr1aug but SGD, 3 folds, seed 0
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:HOTSPOT_AUG = "blur,shift"
$env:HOTSPOT_OPT = "sgd"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [sgd] " + $m) }
Log "start"
foreach ($k in 0, 1, 2) {
    $n = "of" + $k + "_sw_sgd3_s0"
    & $py hotspot_cls.py train fold=$k seed=0 name=$n "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=3e-3 *> ("train_cls_" + $n + ".log")
}
Remove-Item Env:\HOTSPOT_OPT
& $py gray_val.py "sw_lr1aug_s0" "sw_sgd3_s0" "sw_lr1aug_s0+sw_lr1aug_s1" "sw_lr1aug_s0+sw_lr1aug_s1+sw_sgd3_s0" *> gray_val_sgd.log
& $py fit_curves.py sw_sgd3 sw_lr1aug *>> gray_val_sgd.log
Log "done"
