# Score grayscale test IR panels with the three VLMs (one pass each), for a grayscale-hotspot ensemble.
# ASCII-only comments.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
& $py vlm_hotspot.py test preds_test_tta.json gray=1 field=gvlm out=preds_test_tta.json *> gray_vlm.log
& $py vlm_hotspot.py test preds_test_tta.json gray=1 model=8b field=gvlm8 out=preds_test_tta.json *>> gray_vlm.log
& $py vlm_hotspot.py test preds_test_tta.json gray=1 model=ivl field=gvlmI out=preds_test_tta.json *>> gray_vlm.log
