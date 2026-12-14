# GroupKFold fold-ensemble ConvNeXt classifiers (folds 1-3; fold 0 already exists), then test predictions
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
foreach ($k in 1, 2, 3) {
    & $py hotspot_cls.py train fold=$k arch=convnext_tiny name=of${k}_cnx *> train_cls_of${k}_cnx.log
}
& $py fold_ens.py of0_cnx,of1_cnx,of2_cnx,of3_cnx,all_cnx field=hot_cnx_f5 *> fold_ens.log
