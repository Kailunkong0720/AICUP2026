# Variance reduction: 4 more all-data models (seeds 2,3 of Tiny-22k and Small), 8-model average hot_big8,
# and kNN anomaly from a second 22k model (an_knn_22k1) to average with an_knn_22k
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
foreach ($s in 2, 3) {
    & $py hotspot_cls.py train fold=all "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=3e-4 seed=$s name=all_cnx22k_lr3_s$s *> train_cls_all_cnx22k_s$s.log
    & $py hotspot_cls.py train fold=all arch=convnext_small lr=3e-4 seed=$s name=all_cnxs_lr3_s$s *> train_cls_all_cnxs_s$s.log
}
& $py fold_ens.py all_cnx22k_lr3_s0,all_cnx22k_lr3_s1,all_cnx22k_lr3_s2,all_cnx22k_lr3_s3,all_cnxs_lr3_s0,all_cnxs_lr3_s1,all_cnxs_lr3_s2,all_cnxs_lr3_s3 field=hot_big8 *> cls_big8.log
& $py anomaly.py test cls=all_cnx22k_lr3_s1 suffix=_22k1 *>> cls_big8.log
& $py anomaly.py test cls=all_cnxs_lr3_s0 suffix=_s0 *>> cls_big8.log
& $py avg_fields.py an_knn_big=an_knn_22k,an_knn_22k1,an_knn_s0 *>> cls_big8.log
& $py field_agree.py hot_big,hot_big8,hot_cons,an_knn,an_knn_22k,an_knn_22k1,an_knn_s0,an_knn_big,vlm_avg,vlm8_avg,vlmI_avg3 *>> cls_big8.log
