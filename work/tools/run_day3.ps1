# 10/20 afternoon: (1) Qwen3.8 student classifier (5-fold OOF on color panels), (2) Qwen3.8 more views (vflip, prompt 2) on top-5000
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [day3] " + $m) }
Log "student classifier"
& $py student_cls.py teacher=q38_avg5 field=hot_stu epochs=8 lr=1e-4 *> student.log
& $py field_agree.py hot_cc,an_knn,vlm_avg,vlmI_avg3,q38_avg5,hot_stu *>> student.log
& $py hot_physics.py judges q38_avg5,hot_stu *>> student.log
& $py build_variant.py stu_best color=hot_cc,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3,hot_stu w=1.5,1.5,0.5,0.5,0.5,1.5,1 *>> student.log
Log "q38 vflip pass (top-5000)"
& $py vlm_hotspot.py test preds_test_tta.json model=q38 topk=5000 vflip=1 field=q38_v out=preds_test_tta.json *> vlm_q38_more2.log
Log "q38 prompt-2 pass (top-5000)"
& $py vlm_hotspot.py test preds_test_tta.json model=q38 topk=5000 prompt=2 field=q38_q2 out=preds_test_tta.json *>> vlm_q38_more2.log
& $py avg_fields.py q38_avg5v=q38,q38_f,q38_p6,q38_v q38_avg5vq=q38,q38_f,q38_p6,q38_v,q38_q2 *>> vlm_q38_more2.log
& $py field_agree.py hot_cc,an_knn,q38_avg5,q38_v,q38_q2,q38_avg5vq *>> vlm_q38_more2.log
& $py build_variant.py q38h5vq_best color=hot_cc,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg5vq w=1.5,1.5,0.5,0.5,0.5,1.5 *>> vlm_q38_more2.log
& $py build_variant.py q38only5vq_best color=hot_cc,an_knn,q38_avg5vq w=1.5,1.5,3 *>> vlm_q38_more2.log
Log "day3 done"
