# All-data 30%-margin gray classifiers (ConvNeXt-22k, lr 1e-4, blur+shift aug), 4 seeds, then score test gray panels -> hot_m30_4
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [m30all] " + $m) }
Log "start"
$env:HOTSPOT_AUG = "blur,shift"
foreach ($s in 0, 1, 2, 3) {
    $n = "all_sw_m30lr1aug_s" + $s
    if (Test-Path ("runs\hotspot_cls_" + $n + ".pt")) { continue }
    Log ("train " + $n)
    & $py hotspot_cls.py train fold=all seed=$s name=$n "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=1e-4 margin=0.3 *> ("train_cls_" + $n + ".log")
}
Remove-Item Env:\HOTSPOT_AUG
Copy-Item preds_test_tta.json preds_test_tta.json.bak_m30 -Force
& $py fold_ens.py all_sw_m30lr1aug_s0,all_sw_m30lr1aug_s1,all_sw_m30lr1aug_s2,all_sw_m30lr1aug_s3 field=hot_m30_4 *> m30all_score.log
Log "done"
