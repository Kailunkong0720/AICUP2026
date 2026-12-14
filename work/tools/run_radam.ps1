# RAdam vs AdamW (same config as sw_lr1aug: ConvNeXt-22k, lr 1e-4, blur+shift aug), 3 folds, seed 0; starts after run_sgd.ps1
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [radam] " + $m) }
while (-not (Select-String -Path night_master.log -Pattern "\[sgd\] done" -Quiet)) { Start-Sleep 30 }
Log "start"
$env:HOTSPOT_AUG = "blur,shift"
$env:HOTSPOT_OPT = "radam"
foreach ($k in 0, 1, 2) {
    $n = "of" + $k + "_sw_radam_s0"
    & $py hotspot_cls.py train fold=$k seed=0 name=$n "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=1e-4 *> ("train_cls_" + $n + ".log")
}
Remove-Item Env:\HOTSPOT_OPT
& $py gray_val.py "sw_lr1aug_s0" "sw_sgd3_s0" "sw_radam_s0" "sw_lr1aug_s0+sw_radam_s0" "sw_lr1aug_s0+sw_lr1aug_s1" "sw_lr1aug_s0+sw_lr1aug_s1+sw_radam_s0" *> gray_val_radam.log
& $py fit_curves.py sw_radam sw_sgd3 sw_lr1aug *>> gray_val_radam.log
Log "done"
