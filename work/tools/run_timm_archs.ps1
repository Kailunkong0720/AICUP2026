# Recent architectures via timm for the hotspot classifier (oversample 16x).
# For each: fold-0 model (local metrics) + all-data model (submission), then score test panels.
# ASCII-only comments.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:HOTSPOT_OVERSAMPLE = "16"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
$archs = @(
    @("cnxv2", "timm:convnextv2_tiny.fcmae_ft_in22k_in1k"),
    @("effv2", "timm:tf_efficientnetv2_s.in21k_ft_in1k"),
    @("caf", "timm:caformer_s18.sail_in22k_ft_in1k")
)
foreach ($a in $archs) {
    & $py hotspot_cls.py train fold=0 "arch=$($a[1])" "name=of0_$($a[0])" *>> timm_train.log
    & $py hotspot_cls.py train fold=all "arch=$($a[1])" "name=all_$($a[0])" *>> timm_train.log
    Copy-Item preds_test_v2.json "preds_test_all_$($a[0]).json" -Force
    & $py reclassify_hotspot.py "preds_test_all_$($a[0]).json" "fold=all_$($a[0])" *>> timm_train.log
}
$env:HOTSPOT_OVERSAMPLE = "8"
& $py eval_cls.py of0_cnx of0_cnx_os16 of0_cnxv2 of0_effv2 of0_caf *> timm_eval.log
& $py color_agree.py all_cnx all_cnx_os16 all_cnxv2 all_effv2 all_caf *>> timm_eval.log
