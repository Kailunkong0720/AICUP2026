# Night queue 6b: consensus pseudo-label classifier from all 7 judges (mean-rank mode), then candidate
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_night5|run_night6.ps1" }) { Start-Sleep 60 }

& $py consensus_cls.py fields=hot_cnx,vlm_avg,vlm8_avg,vlmI_avg3,vlmJ_avg,glm_avg,mimo_avg name=all_cons7 field=hot_cons7 mode=mean *> cons7.log
& $py avg_fields.py hot_cc7=hot_cnx,hot_cons7 *>> cons7.log
& $py field_agree.py hot_cnx,hot_cons,hot_cons7,hot_cc7,vlm_avg,vlmI_avg3,glm_avg,mimo_avg *>> cons7.log
& $py make_candidate.py cons7_900 fields=hot_cc7,vlm_avg,vlm8_avg,vlmI_avg3,vlmJ_avg,glm_avg,mimo_avg w=6,1,1,1,1,1,1 *>> cons7.log
