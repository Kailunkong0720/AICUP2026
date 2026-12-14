# All-data zoom-jitter gray classifiers (ConvNeXt-22k, lr 1e-4, blur+shift+zoom), 4 seeds; then test scoring:
#   hot_gbest8z = zoom 22k x4 + Small lr1e-4 x4 (same structure as hot_gbest8 with the 22k half replaced)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [zoomall] " + $m) }
Log "start"
$env:HOTSPOT_AUG = "blur,shift,zoom"
foreach ($s in 0, 1, 2, 3) {
    $n = "all_sw_lr1augz_s" + $s
    if (Test-Path ("runs\hotspot_cls_" + $n + ".pt")) { continue }
    Log ("train " + $n)
    & $py hotspot_cls.py train fold=all seed=$s name=$n "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=1e-4 *> ("train_cls_" + $n + ".log")
}
Remove-Item Env:\HOTSPOT_AUG
Copy-Item preds_test_tta.json preds_test_tta.json.bak_zoom -Force
& $py fold_ens.py all_sw_lr1augz_s0,all_sw_lr1augz_s1,all_sw_lr1augz_s2,all_sw_lr1augz_s3,all_sw_cslr1_s0,all_sw_cslr1_s1,all_sw_cslr1_s2,all_sw_cslr1_s3 field=hot_gbest8z *> zoomall_score.log
Log "done"
