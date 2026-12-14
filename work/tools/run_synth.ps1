# Synthetic-hotspot classifier: train excluding official fold 0 (G02), then compare on G02 with the official metric.
# Waits for the prompt-2 VLM scoring to finish. ASCII-only comments.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "vlm_hotspot" }) { Start-Sleep 20 }

& $py synth_cls.py train fold=0 n_syn=2000 *> synth_of0.log
Copy-Item preds_of0_ir640.json preds_of0_syn.json -Force
& $py reclassify_hotspot.py preds_of0_syn.json fold=syn0 *>> synth_of0.log
"=== baseline classifier (of0) ===" | Out-File -Append -Encoding utf8 synth_of0.log
& $py val_mix.py preds_of0_ir640_2stage.json fold=0 n=200,250,300 *>> synth_of0.log
"=== synthetic-spot classifier (syn0) ===" | Out-File -Append -Encoding utf8 synth_of0.log
& $py val_mix.py preds_of0_syn_2stage.json fold=0 n=200,250,300 *>> synth_of0.log
