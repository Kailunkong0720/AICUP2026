# Evaluate hot-spot detector v1 on our GT panels: full image, 2x2 tiles, 3x3 tiles, 2x2 tiles + TTA
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [ext] " + $m) }
& $py ext_det_eval.py run=ext_hot_m *> ext_eval_m.log
& $py ext_det_eval.py run=ext_hot_m tiles=2 *> ext_eval_m_t2.log
& $py ext_det_eval.py run=ext_hot_m tiles=3 *> ext_eval_m_t3.log
$env:EXT_TTA = "1"
& $py ext_det_eval.py run=ext_hot_m tiles=2 *> ext_eval_m_t2tta.log
Log "v1 eval done (ext_eval_m*.log)"
