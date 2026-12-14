# Night queue 3: IR 1024 training-recipe experiments (fold 0) + new VLMs (GLM-4.6V-Flash, Mistral-Small-3.2)
# waits for run_geo_night.ps1 and run_eo_night.ps1
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_geo_night|run_eo_night" }) { Start-Sleep 60 }

# IR recipe: finer mask loss / longer no-mosaic phase
& $py train.py IR 60 fold=0 aug=base imgsz=1024 batch=4 mask_ratio=2 name=IR_of0_1024_mr2 *> train_IR_of0_1024_mr2.log
& $py geo_exp2.py cache IR_of0_1024_mr2 1024 flips=n *> geo_cache_mr2.log
& $py train.py IR 60 fold=0 aug=base imgsz=1024 batch=6 close_mosaic=20 name=IR_of0_1024_cm20 *> train_IR_of0_1024_cm20.log
& $py geo_exp2.py cache IR_of0_1024_cm20 1024 flips=n *> geo_cache_cm20.log

# new VLM families on color test panels (wait for downloads)
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "download_vlm" }) { Start-Sleep 60 }
& $py vlm_probe.py model=glm *> vlm_probe_glm.log
& $py vlm_hotspot.py test preds_test_tta.json model=glm field=glm out=preds_test_tta.json *> vlm_glm.log
& $py vlm_hotspot.py test preds_test_tta.json model=glm flip=1 field=glm_f out=preds_test_tta.json *>> vlm_glm.log
& $py vlm_hotspot.py test preds_test_tta.json model=glm pad=0.6 field=glm_p6 out=preds_test_tta.json *>> vlm_glm.log
& $py vlm_probe.py model=mis *> vlm_probe_mis.log
& $py vlm_hotspot.py test preds_test_tta.json model=mis field=mis out=preds_test_tta.json *> vlm_mis.log
& $py vlm_hotspot.py test preds_test_tta.json model=mis flip=1 field=mis_f out=preds_test_tta.json *>> vlm_mis.log
& $py vlm_hotspot.py test preds_test_tta.json model=mis pad=0.6 field=mis_p6 out=preds_test_tta.json *>> vlm_mis.log
