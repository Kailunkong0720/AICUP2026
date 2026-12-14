# Epoch sweep for the winning backbones (val F1 peaked at epoch 5-8 for 22k): 8 epochs vs 12, two seeds each, fold 0
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = "..\.venv\Scripts\python"
foreach ($s in 0, 1) {
    & $py hotspot_cls.py train fold=0 "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=3e-4 epochs=8 seed=$s name=of0_cnx22k_e8_s$s *> train_cls_of0_cnx22k_e8_s$s.log
    & $py hotspot_cls.py train fold=0 arch=convnext_small lr=3e-4 epochs=8 seed=$s name=of0_cnxs_e8_s$s *> train_cls_of0_cnxs_e8_s$s.log
}
& $py eval_cls.py of0_cnx22k_lr3 of0_cnx22k_lr3_s1 of0_cnxs_lr3 of0_cnxs_lr3_s1 of0_cnx22k_e8_s0 of0_cnx22k_e8_s1 of0_cnxs_e8_s0 of0_cnxs_e8_s1 "ens=of0_cnx22k_lr3,of0_cnx22k_lr3_s1,of0_cnxs_lr3,of0_cnxs_lr3_s1;of0_cnx22k_e8_s0,of0_cnx22k_e8_s1,of0_cnxs_e8_s0,of0_cnxs_e8_s1" *> cls_ep_eval.log
# consensus pseudo-labels from the new ensemble (big classifier + new kNN + 3 VLMs), backbone ConvNeXt-Tiny lr 3e-4
& $py consensus_cls.py fields=hot_ccb,an_knn_22k,vlm_avg,vlm8_avg,vlmI_avg3 name=all_cons3 field=hot_cons3 mode=all *> cons3.log
& $py avg_fields.py hot_ccb3=hot_big,hot_cons3 *>> cons3.log
& $py field_agree.py hot_ccb,hot_ccb3,hot_cons,hot_cons3,an_knn_22k,vlm_avg,vlm8_avg,vlmI_avg3 *>> cons3.log
