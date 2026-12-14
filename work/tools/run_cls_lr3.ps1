# All-data ConvNeXt with lr 3e-4 (stable; G02 0.61-0.64 vs 0.47-0.54 at lr 1e-3), 3 seeds, then test predictions
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
foreach ($s in 0, 1, 2) {
    & $py hotspot_cls.py train fold=all arch=convnext_tiny lr=3e-4 seed=$s name=all_cnx_lr3_s$s *> train_cls_all_lr3_s$s.log
}
& $py fold_ens.py all_cnx_lr3_s0,all_cnx_lr3_s1,all_cnx_lr3_s2 field=hot_cnx_lr3 *> cls_lr3_pred.log
& $py field_agree.py hot_cnx,hot_cnx_lr3,hot_cc,an_knn,vlm_avg,vlm8_avg,vlmI_avg3 *>> cls_lr3_pred.log
