# Prompt 3 ("small distinct bright spot; not uniformly bright, not dark marks") on the three good VLMs, orig + flip
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
& $py vlm_hotspot.py test preds_test_tta.json prompt=3 field=vlm_p3 out=preds_test_tta.json *> vlm_p3.log
& $py vlm_hotspot.py test preds_test_tta.json prompt=3 flip=1 field=vlm_p3f out=preds_test_tta.json *>> vlm_p3.log
& $py avg_fields.py vlm_p3_avg=vlm_p3,vlm_p3f *>> vlm_p3.log
& $py hot_physics.py judges vlm_avg,vlm_p3_avg *>> vlm_p3.log
& $py field_agree.py hot_big8,an_knnh_big,vlm_avg,vlm_p3_avg,vlm8_avg,vlmI_avg3 *>> vlm_p3.log
