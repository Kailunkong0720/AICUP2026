# Night queue 9 (GPU otherwise idle): extra scores for later builds
#  - InternVL-14B third TTA pass (pad 0.6) -> vlmJ_p6
#  - GLM / MiMo on gray test panels -> gglm / gmimo (for a future gray-hotspot ensemble)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
& $py vlm_hotspot.py test preds_test_tta.json model=ivl14 pad=0.6 field=vlmJ_p6 out=preds_test_tta.json *> vlm_night9.log
& $py vlm_hotspot.py test preds_test_tta.json model=glm gray=1 field=gglm out=preds_test_tta.json *>> vlm_night9.log
& $py vlm_hotspot.py test preds_test_tta.json model=mimo gray=1 field=gmimo out=preds_test_tta.json *>> vlm_night9.log
& $py avg_fields.py vlmJ_avg3=vlmJ,vlmJ_f,vlmJ_p6 *>> vlm_night9.log
