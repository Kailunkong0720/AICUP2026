# Final classifier: cnxB (convnext_tiny, lr 3e-4, 20 epochs, crop 80x120), 3 seeds, all data; then score test panels.
# ASCII-only comments.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
foreach ($s in 0, 1, 2) {
    & $py hotspot_cls.py train fold=all arch=convnext_tiny lr=3e-4 epochs=20 crop=80x120 "seed=$s" "name=all_cnxB_s$s" *>> final_cnxB.log
    Copy-Item preds_test_v2.json "preds_test_cnxB_s$s.json" -Force
    & $py reclassify_hotspot.py "preds_test_cnxB_s$s.json" "fold=all_cnxB_s$s" *>> final_cnxB.log
}
