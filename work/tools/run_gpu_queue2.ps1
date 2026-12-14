# GPU queue (sequential, so jobs never compete for VRAM). ASCII-only comments.
# 1) early-stopped LoRA on all data (50 steps, lr 3e-5) + score color test panels -> vlm_ft2
# 2) Qwen3-VL-8B (4-bit) zero-shot, 3 crops (orig / flip / pad 0.6) -> vlm8, vlm8_f, vlm8_p6
# 3) YOLO26-seg IR panel model on official fold 0 (30 epochs) + official eval
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "vlm_lora|vlm_hotspot" }) { Start-Sleep 30 }

& $py vlm_lora.py train name=all_early lr=3e-5 max_steps=50 *> lora_all_early.log
& $py vlm_hotspot.py test preds_test_tta.json adapter=runs\vlm_lora_all_early field=vlm_ft2 out=preds_test_tta.json *> lora_early_score.log

& $py vlm_hotspot.py test preds_test_tta.json model=8b field=vlm8 out=preds_test_tta.json *> vlm8.log
& $py vlm_hotspot.py test preds_test_tta.json model=8b flip=1 field=vlm8_f out=preds_test_tta.json *>> vlm8.log
& $py vlm_hotspot.py test preds_test_tta.json model=8b pad=0.6 field=vlm8_p6 out=preds_test_tta.json *>> vlm8.log

& $py train.py IR 30 fold=0 aug=base model=yolo26m-seg.pt name=IR_of0_y26 *> train_IR_of0_y26.log
& $py eval_official.py fold=0 mods=IR IR=IR_of0_y26 cls=of0 out=preds_of0_y26.json hotspot=0.02,0.05 *> eval_y26.log
