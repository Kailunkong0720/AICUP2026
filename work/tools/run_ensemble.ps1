# 三者 ensemble：原分類器 + VLM + VLM pseudo-label 彩色分類器 -> submission_P.json
# （DINOv2 也會評分並記錄驗證結果，但因為在密集場景失效，沒有放進平均）
# 用法：powershell -ExecutionPolicy Bypass -File work\tools\run_ensemble.ps1
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"

# 等 IR 解析度比較（run_ir_hires.ps1）跑完，避免兩邊搶顯示卡
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_ir_hires" }) { Start-Sleep 60 }

& $py color_cls.py src=preds_test_v2_2stage_vlm.json *> ens_color_cls.log
& $py dino_hotspot.py val *> ens_dino_val.log
& $py dino_hotspot.py test src=preds_test_v2_2stage_vlm_c.json pseudo=1 *> ens_dino_test.log
# DINOv2 在官方 fold 0（遠拍密集場景）AUC 只有 0.41，比亂猜還差，所以不放進 ensemble
& $py mix_scores.py preds_test_v2_2stage_vlm_c_d.json fields=hot,vlm,hot_c out=preds_test_ens.json *> ens_mix.log

# 彩色 hotspot 數量和 H / L / O 一樣取 821 個，方便公平比較；文字用 M 的 crack 保險句
$t = & $py tools\topn_threshold.py preds_test_ens.json mix 821
& $py build_submission.py preds=preds_test_ens.json hotspot=0.8 mix_color=$t reasons=reasons_M.json out=submission_P.json *> ens_build.log
