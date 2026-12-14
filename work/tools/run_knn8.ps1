# kNN anomaly from all 8 big classifiers (3 already done: 22k s0, 22k s1, small s0), average -> an_knn_big8
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
foreach ($m in @(@("all_cnx22k_lr3_s2","_22k2"), @("all_cnx22k_lr3_s3","_22k3"), @("all_cnxs_lr3_s1","_s1"), @("all_cnxs_lr3_s2","_s2"), @("all_cnxs_lr3_s3","_s3"))) {
    & $py anomaly.py test "cls=$($m[0])" "suffix=$($m[1])" *>> knn8.log
}
& $py avg_fields.py an_knn_big8=an_knn_22k,an_knn_22k1,an_knn_22k2,an_knn_22k3,an_knn_s0,an_knn_s1,an_knn_s2,an_knn_s3 *>> knn8.log
& $py field_agree.py hot_big8,hot_cons,an_knn,an_knn_big,an_knn_big8,vlm_avg,vlm8_avg,vlmI_avg3 *>> knn8.log
& $py make_candidate.py big8k8_900 fields=hot_big8,hot_cons,an_knn_big8,vlm_avg,vlm8_avg,vlmI_avg3 w=0.75,0.75,1.5,1,1,1 *>> knn8.log
& $py geo_eo.py set submission_TC_big8k8_900_poly2.json submission_TC_big8k8_900_eoL.json run=EO_all_L *>> knn8.log
