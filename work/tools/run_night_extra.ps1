# Extra overnight queue (after run_night_master.ps1): ConvNeXt-Small at lr 1e-4 (22k at 1e-4 improved G04 0.475 -> 0.717)
# folds 0,1,2 x seeds 0,1, then gray validation including mixes with sw_lr1
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [extra] " + $m) }
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_night_master" }) { Start-Sleep 60 }
Log "start Small lr 1e-4 sweep"
foreach ($k in 0, 1, 2) {
    foreach ($s in 0, 1) {
        $name = "of" + $k + "_sw_cslr1_s" + $s
        & $py hotspot_cls.py train fold=$k seed=$s name=$name arch=convnext_small lr=1e-4 *> ("train_cls_" + $name + ".log")
    }
}
& $py gray_val.py "sw_cslr1_s0+sw_cslr1_s1" "sw_lr1_s0+sw_lr1_s1+sw_cslr1_s0+sw_cslr1_s1" "sw_lr1_s0+sw_lr1_s1" "c22_s0+c22_s1+cs_s0+cs_s1" *> gray_val_extra.log
Log "Small lr 1e-4 sweep + gray_val done"
