# Extra queue 3 (after extra2): combine the two winners in single models - lr 1e-4 + blur/shift augmentation (22k),
# and Small + augmentation; then re-run night_auto.py so the final report / candidates include them
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [extra3] " + $m) }
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_night_master|run_night_extra.ps1|run_night_extra2" }) { Start-Sleep 60 }
Log "start lr1e-4+aug (22k) and Small+aug"
$env:HOTSPOT_AUG = "blur,shift"
foreach ($k in 0, 1, 2) {
    foreach ($s in 0, 1) {
        $n1 = "of" + $k + "_sw_lr1aug_s" + $s
        & $py hotspot_cls.py train fold=$k seed=$s name=$n1 "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=1e-4 *> ("train_cls_" + $n1 + ".log")
        $n2 = "of" + $k + "_sw_csaug_s" + $s
        & $py hotspot_cls.py train fold=$k seed=$s name=$n2 arch=convnext_small lr=3e-4 *> ("train_cls_" + $n2 + ".log")
    }
}
$env:HOTSPOT_AUG = ""
& $py gray_val.py "sw_lr1aug_s0+sw_lr1aug_s1" "sw_csaug_s0+sw_csaug_s1" "sw_lr1aug_s0+sw_lr1aug_s1+sw_csaug_s0+sw_csaug_s1" *> gray_val_extra3.log
Log "extra3 gray_val done; re-run night_auto"
& $py night_auto.py *> night_auto2.log
Log "night_auto (final) done (exit $LASTEXITCODE)"
