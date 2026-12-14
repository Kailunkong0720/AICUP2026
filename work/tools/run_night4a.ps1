# After GLM + Mistral passes finish (night3c moved on to IR training): average TTA fields, agreement, build candidates
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (-not (Test-Path train_IR_of0_1024_mr2.log)) { Start-Sleep 60 }
Start-Sleep 30
& $py avg_fields.py glm_avg=glm,glm_f,glm_p6 mis_avg=mis,mis_f,mis_p6 *> night4a.log
& $py field_agree.py hot_cnx,vlm_avg,vlm8_avg,vlmI_avg3,vlmJ_avg,an_knn,glm_avg,mis_avg *>> night4a.log
& $py make_candidate.py glm_900 fields=hot_cnx,vlm_avg,vlm8_avg,vlmI_avg3,glm_avg w=4,1,1,1,1 *>> night4a.log
& $py make_candidate.py mis_900 fields=hot_cnx,vlm_avg,vlm8_avg,vlmI_avg3,mis_avg w=4,1,1,1,1 *>> night4a.log
& $py make_candidate.py glmmis_900 fields=hot_cnx,vlm_avg,vlm8_avg,vlmI_avg3,glm_avg,mis_avg w=5,1,1,1,1,1 *>> night4a.log
& $py make_candidate.py v6_900 fields=hot_cnx,vlm_avg,vlm8_avg,vlmI_avg3,vlmJ_avg,glm_avg,mis_avg w=6,1,1,1,1,1,1 *>> night4a.log
