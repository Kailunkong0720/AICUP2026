# 10/20 daytime queue 2 (after run_q38_more.ps1):
#  1) gray: ConvNeXt-Small lr 1e-4 + blur/shift aug, folds 0-2 x 2 seeds, curves + rank-avg validation
#  2) color: consensus pseudo-label classifier with Qwen3.8 in the teacher set (hot_cnx, 3 VLMs, q38_avg3), 2 seeds
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
function Log($m) { Add-Content -Path night_master.log -Value ((Get-Date -Format "MM-dd HH:mm") + " [day2] " + $m) }
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match "run_q38_more" }) { Start-Sleep 60 }
Log "start Small lr1e-4 + aug"
$env:HOTSPOT_AUG = "blur,shift"
foreach ($k in 0, 1, 2) {
    foreach ($s in 0, 1) {
        $n = "of" + $k + "_sw_cslr1aug_s" + $s
        & $py hotspot_cls.py train fold=$k seed=$s name=$n arch=convnext_small lr=1e-4 *> ("train_cls_" + $n + ".log")
    }
}
$env:HOTSPOT_AUG = ""
& $py fit_curves.py sw_cslr1aug sw_cslr1 sw_lr1aug *> day2_curves.log
$env:GV_RANK = "1"
& $py gray_val.py "sw_cslr1aug_s0+sw_cslr1aug_s1" "sw_lr1aug_s0+sw_lr1aug_s1+sw_cslr1aug_s0+sw_cslr1aug_s1" "sw_lr1aug_s0+sw_lr1aug_s1+sw_cslr1_s0+sw_cslr1_s1+sw_cslr1aug_s0+sw_cslr1aug_s1" "sw_lr1aug_s0+sw_lr1aug_s1+sw_cslr1_s0+sw_cslr1_s1" *> gray_val_day2.log
$env:GV_RANK = ""
Log "gray day2 done; consensus with q38 teacher"
foreach ($s in 0, 1) {
    & $py consensus_cls.py fields=hot_cnx,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3 arch=convnext_tiny seed=$s name=all_consq_s$s field=hot_consq_s$s mode=all *>> consq.log
}
& $py avg_fields.py hot_consq=hot_consq_s0,hot_consq_s1 hot_ccq=hot_cnx,hot_consq *>> consq.log
& $py field_agree.py hot_cc,hot_ccq,hot_cons,hot_consq,an_knn,vlm_avg,vlmI_avg3,q38_avg3 *>> consq.log
& $py build_variant.py consq_best color=hot_ccq,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3 w=1.5,1.5,0.5,0.5,0.5,1.5 *>> consq.log
Log "day2 done"
