# After v3 detector training ends: remap sweep on the final best.pt (test-set proxies: bright-spot share of top 900, overlap with other judges)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [ext] " + $m) }
while (Get-Process -Id 10244,42560 -ErrorAction SilentlyContinue) { Start-Sleep 30 }
Log "v3 training finished; remap sweep on best.pt"
& $py ext_remap_sweep.py run=ext_hot3_m "settings=none;60,160;75,165;90,170;100,180" *> remap_sweep_v3.log
Log "v3 remap sweep done (remap_sweep_v3.log)"
