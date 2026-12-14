# Zoom-jitter follow-ups: (1) color consensus classifier (hot_consq recipe) with blur+shift+zoom -> hot_consz / hot_ccz
#                         (2) gray ConvNeXt-Small lr 1e-4 with blur+shift+zoom (sw_cslr1z), 3 folds x 2 seeds, validated vs current zoom set
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [zoom2] " + $m) }
Log "start"
$env:HOTSPOT_AUG = "blur,shift,zoom"
Copy-Item preds_test_tta.json preds_test_tta.json.bak_consz -Force
Log "consensus zoom"
& $py cons_margin.py margin=0 seeds=0,1 field=hot_consz cc=hot_ccz *> cons_zoom.log
foreach ($k in 0, 1, 2) {
    foreach ($s in 0, 1) {
        $n = "of" + $k + "_sw_cslr1z_s" + $s
        if (Test-Path ("runs\hotspot_cls_" + $n + ".pt")) { continue }
        Log ("train " + $n)
        & $py hotspot_cls.py train fold=$k seed=$s name=$n arch=convnext_small lr=1e-4 *> ("train_cls_" + $n + ".log")
    }
}
Remove-Item Env:\HOTSPOT_AUG
$z = "sw_lr1augz_s0+sw_lr1augz_s1"
& $py gray_val.py ("sw_lr1aug_s0+sw_lr1aug_s1+sw_cslr1_s0+sw_cslr1_s1") ($z + "+sw_cslr1_s0+sw_cslr1_s1") "sw_cslr1_s0+sw_cslr1_s1" "sw_cslr1z_s0+sw_cslr1z_s1" ($z + "+sw_cslr1z_s0+sw_cslr1z_s1") *> gray_val_zoom2.log
& $py gray_pool.py ("sw_lr1aug_s0+sw_lr1aug_s1+sw_cslr1_s0+sw_cslr1_s1") ($z + "+sw_cslr1_s0+sw_cslr1_s1") ($z + "+sw_cslr1z_s0+sw_cslr1z_s1") *>> gray_val_zoom2.log
Log "done"
