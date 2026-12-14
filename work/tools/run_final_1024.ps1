# 全部資料訓練 1024 IR，和 640 的 hotspot 判斷混合（hybrid_ir.py），產生 submission_Q / R
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_ensemble|run_vlm_val" }) { Start-Sleep 60 }

& $py train.py IR 60 data=all aug=base imgsz=1024 batch=6 name=IR_all_1024 *> train_IR_all_1024.log
& $py infer.py test mods=IR IR=IR_all_1024 imgsz_IR=1024 out=preds_test_ir1024.json *> final_infer_1024.log
& $py reclassify_hotspot.py preds_test_ir1024.json fold=all *>> final_infer_1024.log

# Q：門檻同 H（灰階 0.8、彩色 0.5），面板換成 1024；文字同 M
& $py hybrid_ir.py preds_test_v2_2stage.json preds_test_ir1024_2stage.json preds_test_hybQ_2stage.json hot=0.8 hot_color=0.5 *> final_build.log
& $py build_submission.py preds=preds_test_hybQ_2stage.json hotspot=0.8 hotspot_color=0.5 reasons=reasons_M.json out=submission_Q.json *>> final_build.log
# R：同 Q，但彩色門檻 0.05（本地驗證顯示低門檻較好）
& $py hybrid_ir.py preds_test_v2_2stage.json preds_test_ir1024_2stage.json preds_test_hybR_2stage.json hot=0.8 hot_color=0.05 *>> final_build.log
& $py build_submission.py preds=preds_test_hybR_2stage.json hotspot=0.8 hotspot_color=0.05 reasons=reasons_M.json out=submission_R.json *>> final_build.log
# S：同 Q，彩色門檻 0.2（和 Q 0.5、R 0.05 湊成門檻曲線）
& $py hybrid_ir.py preds_test_v2_2stage.json preds_test_ir1024_2stage.json preds_test_hybS_2stage.json hot=0.8 hot_color=0.2 *>> final_build.log
& $py build_submission.py preds=preds_test_hybS_2stage.json hotspot=0.8 hotspot_color=0.2 reasons=reasons_M.json out=submission_S.json *>> final_build.log
