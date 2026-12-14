# Consensus pseudo-label classifier round 4: labels from the big8 ensemble, ConvNeXt-Tiny-22k backbone, 2 seeds
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
$f = "fields=hot_big8,an_knn_big,vlm_avg,vlm8_avg,vlmI_avg3"
& $py consensus_cls.py $f "arch=timm:convnext_tiny.fb_in22k_ft_in1k" seed=0 name=all_cons4_s0 field=hot_cons4_s0 mode=all *> cons4.log
& $py consensus_cls.py $f "arch=timm:convnext_tiny.fb_in22k_ft_in1k" seed=1 name=all_cons4_s1 field=hot_cons4_s1 mode=all *>> cons4.log
& $py avg_fields.py hot_cons4=hot_cons4_s0,hot_cons4_s1 *>> cons4.log
& $py field_agree.py hot_big8,hot_cons,hot_cons4_s0,hot_cons4_s1,hot_cons4,an_knn_big,vlm_avg,vlm8_avg,vlmI_avg3 *>> cons4.log
