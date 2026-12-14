# -*- coding: utf-8 -*-
"""conan-gpu 11/28：全資料 PV-HSD 面板模型（pvpanel_all_s{0,1,2}.pt，只用 PV-HSD 訓練、沒看過 AICUP 標籤）
對 AICUP 訓練面板的測試調色盤上色視角 Xc 打分 → results/pvpanel_all_xc.npy（3 seed 平均，列順序 = load_dataset = conan_synth_*.csv）。
用途：在同一份合成上色真標籤上，看把 pvpanel 加進 f3（dt + PV-HSD 偵測器 + HSA R0）是否更好。
用法：python conan_pvpanel_predict_xc.py
"""
import os
import numpy as np
import torch
import timm
import conan_pvpanel_train as T

e = np.load(os.path.join(T.DATA, "conan_aicup_eval.npz")); Xc = e["Xc"]
P = []
for s in (0, 1, 2):
    m = timm.create_model(T.ARCH, pretrained=False, num_classes=1).cuda()
    m.load_state_dict(torch.load(os.path.join(T.DATA, "pvpanel_all_s%d.pt" % s), map_location="cuda"))
    P.append(T.predict(m, Xc)); print("seed %d：AUC %.3f AP %.3f" % (s, T.auc(e["y"].astype(int), P[-1]), T.ap(e["y"].astype(int), P[-1])), flush=True)
p = np.mean(P, 0); np.save(os.path.join(T.RES, "pvpanel_all_xc.npy"), p)
print("平均：AUC %.3f AP %.3f → results/pvpanel_all_xc.npy" % (T.auc(e["y"].astype(int), p), T.ap(e["y"].astype(int), p)), flush=True)
