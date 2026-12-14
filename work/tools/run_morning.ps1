# Early-morning queue (04:40 ->): Qwen3.8 pass 3 (pad 0.6) and 2 more seeds of the best gray mix, then rebuild candidates
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [morning] " + $m) }
Log "start: gray best-mix seeds 2,3"
$env:HOTSPOT_AUG = "blur,shift"
foreach ($s in 2, 3) {
    & $py hotspot_cls.py train fold=all seed=$s name=all_sw_lr1aug_s$s "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=1e-4 *> train_cls_all_sw_lr1aug_s$s.log
}
$env:HOTSPOT_AUG = ""
foreach ($s in 2, 3) {
    & $py hotspot_cls.py train fold=all seed=$s name=all_sw_cslr1_s$s arch=convnext_small lr=1e-4 *> train_cls_all_sw_cslr1_s$s.log
}
& $py fold_ens.py all_sw_lr1aug_s0,all_sw_lr1aug_s1,all_sw_lr1aug_s2,all_sw_lr1aug_s3,all_sw_cslr1_s0,all_sw_cslr1_s1,all_sw_cslr1_s2,all_sw_cslr1_s3 field=hot_gbest8 *> morning.log
& $py build_variant.py gbest8_g20r gfield=hot_gbest8 *>> morning.log
Log "gray 8-model version built; q38 pass 3"
& $py vlm_hotspot.py test preds_test_tta.json model=q38 topk=3000 pad=0.6 field=q38_p6 out=preds_test_tta.json *>> vlm_q38.log
& $py avg_fields.py q38_avg3=q38,q38_f,q38_p6 *>> morning.log
& $py build_variant.py q38heavy3 color=hot_cc,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3 w=1.5,1.5,0.5,0.5,0.5,1.5 *>> morning.log
& $py build_variant.py q38heavy3_gbest8 color=hot_cc,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3 w=1.5,1.5,0.5,0.5,0.5,1.5 gfield=hot_gbest8 *>> morning.log
Log "morning queue done"
