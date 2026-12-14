# Compare hotspot-classifier backbones on official fold 0 (G02 held out), official metric via val_mix.
# Baseline resnet18 (of0): hotspot 0.438 at N=250. ASCII-only comments.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
foreach ($pair in @(@("of0_r50", "resnet50"), @("of0_cnx", "convnext_tiny"), @("of0_eff", "efficientnet_b0"))) {
    $n = $pair[0]; $a = $pair[1]
    & $py hotspot_cls.py train fold=0 "arch=$a" "name=$n" *> "bb_$n.log"
    Copy-Item preds_of0_ir640.json "preds_bb_$n.json" -Force
    & $py reclassify_hotspot.py "preds_bb_$n.json" "fold=$n" *>> "bb_$n.log"
    & $py val_mix.py "preds_bb_$($n)_2stage.json" fold=0 n=200,250,300 *>> "bb_$n.log"
}
