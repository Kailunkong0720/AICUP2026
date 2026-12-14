# Hotspot-classifier sweep on official fold 0 (G02 held out). Baselines: of0 (resnet18) 0.438, of0_cnx 0.536 at N=250.
# ASCII-only comments.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
$runs = @(
    "arch=convnext_tiny seed=1 name=of0_cnx_s1",
    "arch=convnext_tiny seed=2 name=of0_cnx_s2",
    "arch=convnext_small name=of0_cnxs",
    "arch=swin_t name=of0_swin",
    "arch=regnet_y_1_6gf name=of0_regy",
    "arch=convnext_tiny lr=3e-4 name=of0_cnx_lr3",
    "arch=convnext_tiny epochs=20 name=of0_cnx_e20",
    "arch=convnext_tiny crop=80x120 name=of0_cnx_c80"
)
foreach ($r in $runs) {
    $args_ = @("hotspot_cls.py", "train", "fold=0") + $r.Split(" ")
    & $py @args_ *>> cls_sweep_train.log
}
& $py eval_cls.py of0 of0_cnx of0_cnx_s1 of0_cnx_s2 of0_cnxs of0_swin of0_regy of0_cnx_lr3 of0_cnx_e20 of0_cnx_c80 "ens=of0_cnx,of0_cnx_s1,of0_cnx_s2;of0_cnx,of0_cnxs;of0_cnx,of0_swin;of0_cnx,of0_cnx_s1,of0_cnx_s2,of0_cnxs,of0_swin" *> cls_sweep_eval.log
