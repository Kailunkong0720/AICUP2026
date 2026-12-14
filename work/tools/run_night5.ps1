# Night queue 5: MiMo-VL (3 TTA passes) after night3c, then candidates with GLM + MiMo
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_night3c" }) { Start-Sleep 60 }

& $py vlm_hotspot.py test preds_test_tta.json model=mimo field=mimo out=preds_test_tta.json *> vlm_mimo.log
& $py vlm_hotspot.py test preds_test_tta.json model=mimo flip=1 field=mimo_f out=preds_test_tta.json *>> vlm_mimo.log
& $py vlm_hotspot.py test preds_test_tta.json model=mimo pad=0.6 field=mimo_p6 out=preds_test_tta.json *>> vlm_mimo.log
& $py avg_fields.py mimo_avg=mimo,mimo_f,mimo_p6 *> night5.log
& $py field_agree.py hot_cnx,vlm_avg,vlm8_avg,vlmI_avg3,vlmJ_avg,an_knn,glm_avg,mimo_avg *>> night5.log
& $py make_candidate.py mimo_900 fields=hot_cnx,vlm_avg,vlm8_avg,vlmI_avg3,mimo_avg w=4,1,1,1,1 *>> night5.log
& $py make_candidate.py glmmimo_900 fields=hot_cnx,vlm_avg,vlm8_avg,vlmI_avg3,glm_avg,mimo_avg w=5,1,1,1,1,1 *>> night5.log
& $py make_candidate.py v6_900 fields=hot_cnx,vlm_avg,vlm8_avg,vlmI_avg3,vlmJ_avg,glm_avg,mimo_avg w=6,1,1,1,1,1,1 *>> night5.log
