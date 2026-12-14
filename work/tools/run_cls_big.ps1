# All-data ConvNeXt-Tiny-22k + ConvNeXt-Small at lr 3e-4 (G02 ensemble 0.736/0.687/0.640), 2 seeds each
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
foreach ($s in 0, 1) {
    & $py hotspot_cls.py train fold=all "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=3e-4 seed=$s name=all_cnx22k_lr3_s$s *> train_cls_all_cnx22k_s$s.log
    & $py hotspot_cls.py train fold=all arch=convnext_small lr=3e-4 seed=$s name=all_cnxs_lr3_s$s *> train_cls_all_cnxs_s$s.log
}
& $py fold_ens.py all_cnx22k_lr3_s0,all_cnx22k_lr3_s1,all_cnxs_lr3_s0,all_cnxs_lr3_s1 field=hot_big *> cls_big_pred.log
& $py anomaly.py test cls=all_cnx22k_lr3_s0 suffix=_22k *>> cls_big_pred.log
& $py avg_fields.py hot_ccb=hot_big,hot_cons *>> cls_big_pred.log
& $py field_agree.py hot_cnx,hot_cnx_lr3,hot_big,hot_cc,hot_ccb,an_knn,an_knn_22k,vlm_avg,vlm8_avg,vlmI_avg3 *>> cls_big_pred.log
