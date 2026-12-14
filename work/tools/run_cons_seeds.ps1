# Variance reduction for the LB-proven consensus classifier: same recipe (4 judges, mode all, ConvNeXt-Tiny 1k, lr 3e-4), seeds 1-3
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
foreach ($s in 1, 2, 3) {
    & $py consensus_cls.py fields=hot_cnx,vlm_avg,vlm8_avg,vlmI_avg3 arch=convnext_tiny seed=$s name=all_cons_s$s field=hot_cons_s$s mode=all *>> cons_seeds.log
}
& $py avg_fields.py hot_cons_m=hot_cons,hot_cons_s1,hot_cons_s2,hot_cons_s3 hot_ccm=hot_cnx,hot_cons_m *>> cons_seeds.log
& $py field_agree.py hot_cnx,hot_cons,hot_cons_s1,hot_cons_s2,hot_cons_s3,hot_cons_m,hot_cc,hot_ccm,an_knn,vlm_avg,vlm8_avg,vlmI_avg3 *>> cons_seeds.log
& $py make_candidate.py consMknn_900 fields=hot_ccm,an_knn,vlm_avg,vlm8_avg,vlmI_avg3 w=1.5,1.5,1,1,1 *>> cons_seeds.log
& $py geo_eo.py set submission_TC_consMknn_900_poly2.json submission_TC_consMknn_900_eoL.json run=EO_all_L *>> cons_seeds.log
