# Night stage A: fold 1 / fold 2 classifiers for multi-scene gray validation (fold 0 models already exist)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
foreach ($k in 1, 2) {
    & $py hotspot_cls.py train fold=$k arch=resnet18 name=of${k}_r18 *> train_cls_of${k}_r18.log
    foreach ($s in 0, 1) {
        & $py hotspot_cls.py train fold=$k "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=3e-4 seed=$s name=of${k}_c22_s$s *> train_cls_of${k}_c22_s$s.log
        & $py hotspot_cls.py train fold=$k arch=convnext_small lr=3e-4 seed=$s name=of${k}_cs_s$s *> train_cls_of${k}_cs_s$s.log
    }
}
& $py gray_val.py *> gray_val_a.log
