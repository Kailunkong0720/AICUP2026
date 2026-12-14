# Extra queue 2 (after run_night_extra.ps1): fewer epochs at lr 1e-4 (val F1 peaked at epoch 1-9, dropped by epoch 12)
# ConvNeXt-22k lr 1e-4, 6 epochs, folds 0,1,2 x seeds 0,1
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [extra2] " + $m) }
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_night_master|run_night_extra.ps1" }) { Start-Sleep 60 }
Log "start 22k lr 1e-4 6 epochs"
foreach ($k in 0, 1, 2) {
    foreach ($s in 0, 1) {
        $name = "of" + $k + "_sw_lr1e6_s" + $s
        & $py hotspot_cls.py train fold=$k seed=$s name=$name "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=1e-4 epochs=6 *> ("train_cls_" + $name + ".log")
    }
}
& $py gray_val.py "sw_lr1e6_s0+sw_lr1e6_s1" "sw_lr1_s0+sw_lr1_s1" "sw_lr1e6_s0+sw_lr1e6_s1+sw_cslr1_s0+sw_cslr1_s1" *> gray_val_extra2.log
Log "22k lr 1e-4 6 epochs + gray_val done"
