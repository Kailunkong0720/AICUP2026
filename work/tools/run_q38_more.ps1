# 10/20 daytime: (1) Qwen3.8 on gray G02 GT panels (does it work on gray?), (2) extend Qwen3.8 color scoring 3000 -> 5000
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [q38more] " + $m) }
Log "q38 gray G02 validation"
& $py vlm_hotspot.py val model=q38 n=800 *> vlm_q38_grayval.log
Log "q38 extend 3000->5000 (3 passes)"
& $py vlm_hotspot.py test preds_test_tta.json model=q38 topk=5000 topk_prev=3000 field=q38 out=preds_test_tta.json *> vlm_q38_ext.log
& $py vlm_hotspot.py test preds_test_tta.json model=q38 topk=5000 topk_prev=3000 flip=1 field=q38_f out=preds_test_tta.json *>> vlm_q38_ext.log
& $py vlm_hotspot.py test preds_test_tta.json model=q38 topk=5000 topk_prev=3000 pad=0.6 field=q38_p6 out=preds_test_tta.json *>> vlm_q38_ext.log
& $py avg_fields.py q38_avg5=q38,q38_f,q38_p6 *>> vlm_q38_ext.log
& $py build_variant.py q38h5_gbest8 color=hot_cc,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg5 w=1.5,1.5,0.5,0.5,0.5,1.5 *>> vlm_q38_ext.log
& $py build_variant.py q38only5_gbest8 color=hot_cc,an_knn,q38_avg5 w=1.5,1.5,3 *>> vlm_q38_ext.log
Log "q38more done"
