# -*- coding: utf-8 -*-
"""用存好的 DLLP-CNN 權重重算分數（12/10）。輸入處理、翻轉 TTA、seed 平均和 dllp_cnn.py / dllp_cnn2.py / dllp_cnn3.py 的訓練後推論相同。
用法：python dllp_cnn_infer.py ver=1|2|3 weights=<前綴，例如 runs/dllp_retrain/v1> out=<輸出 json>
（權重檔 = <前綴>_s0.pt、_s1.pt …，v1 / v2 各 5 個、v3 6 個）"""
import glob, json, os, sys
import numpy as np
import torch, torch.nn as nn, torchvision

HERE = os.path.dirname(os.path.abspath(__file__)); o = dict(a.split("=", 1) for a in sys.argv[1:])
import dllp_cnn as DC
if o["ver"] == "3":
    import dllp_cnn3                                     # 換成含周圍面板的 128×96 裁切
keys, idx, X, *_ = DC.load_all(); P = []
fs = sorted(glob.glob(os.path.join(HERE, o["weights"] + "_s*.pt"))); assert fs, "找不到權重"
for f in fs:
    net = torchvision.models.resnet18(weights=None); net.fc = nn.Linear(512, 1)
    net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True)); net = net.cuda().eval(); out = np.zeros(len(X), np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for a in range(0, len(X), 1024):
            xb = X[a:a + 1024]
            out[a:a + 1024] = ((torch.sigmoid(net(DC.T(xb).cuda()).float().view(-1)) + torch.sigmoid(net(DC.T(xb[:, :, ::-1]).cuda()).float().view(-1))) / 2).cpu().numpy()
    P.append(out); print(os.path.basename(f), float(out.mean()), flush=True)
S = {}
for (k, j), v in zip(keys, np.mean(P, 0)):
    S.setdefault(k, {})[str(j)] = round(float(v), 6)
json.dump(S, open(os.path.join(HERE, o["out"]), "w")); print("→", o["out"])
