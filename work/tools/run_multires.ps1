# EO_all_L full-image inference at extra resolutions (for more merge fixes), then restart the EO 1600 fold-0 training
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [multires] " + $m) }
foreach ($s in 2560, 1600, 2880) {
    Log "EO_all_L full $s"
    & $py geo_eo.py set submission_TC_consq_best_eoL.json ("tmp_full_" + $s + ".json") run=EO_all_L tiles=0 imgsz_full=$s *> ("geo_full_" + $s + ".log")
    Remove-Item ("..\tmp_full_" + $s + ".json") -ErrorAction SilentlyContinue
}
Log "inference done; restart EO_f0_1600 training"
Remove-Item -Recurse -Force runs\EO_f0_1600 -ErrorAction SilentlyContinue
$p = Start-Process powershell -WindowStyle Hidden -PassThru -ArgumentList ("-NoProfile -ExecutionPolicy Bypass -File " + (Join-Path $PSScriptRoot "run_eo1600.ps1"))
Log "multires done"
