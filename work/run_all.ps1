# 從頭複現整個流程：資料轉換 -> 訓練 -> 調門檻 -> 產生 submission.json
# 用法（在 C:\AICUP_太陽面板 底下）：powershell -ExecutionPolicy Bypass -File work\run_all.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
Set-Location $PSScriptRoot
$py = "..\.venv\Scripts\python"

& $py prepare.py            # 1. LabelMe JSON -> YOLO-seg，切 train/val
& $py train.py IR 100       # 2. 訓練 IR 模型（hotspot）
& $py train.py EO 60       # 3. 訓練 EO 模型（crack）
& $py pick_reasons.py       # 4. 挑根因代表句 -> reasons.json
& $py infer.py val          # 5. 驗證集推論
& $py evaluate.py           # 6. 調 confidence 門檻、估分 -> thresholds.json
& $py infer.py test         # 7. 測試集推論
& $py build_submission.py   # 8. 產生 ..\submission.json 並做格式檢查
