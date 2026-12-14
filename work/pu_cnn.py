# -*- coding: utf-8 -*-
"""12/1 晚 主線：外觀 PU-CNN —— 方框面板（方框先 inpaint 抹掉）= 彩色測試域正例，學「熱點外觀」而不是方框。全自動、不讀排行榜已知集。
正例：第 2 輪方框面板（sq_cnn_hits_r2_f → sq_cnn_add.panels）；面板內每個方框中心半徑 7 px inpaint（TELEA）。
負例：未選、無方框彩色面板；同樣在面板內隨機 1–2 處做半徑 7 px inpaint（避免模型用修補痕跡當捷徑）。
輸入：面板外接框裁切（多邊形外塗黑）→ 96×64；ResNet18（ImageNet 權重）微調。
影像分組 5 折：OOF 給訓練面板打分；不在訓練中的面板（目前選片）= 5 折平均。
輸出 work/pu_cnn_scores.json；印 CV AUC / AP（P vs U）。
用法：python pu_cnn.py base=<提交檔> [epochs=8]
"""
import json, os, random, sys
import numpy as np
import cv2
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
dev = "cuda"
H_, W_ = 96, 64


def crop(img, poly):
    p = np.asarray(poly, np.float32); x0, y0 = np.floor(p.min(0)).astype(int) - 2; x1, y1 = np.ceil(p.max(0)).astype(int) + 2
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, img.shape[1]), min(y1, img.shape[0])
    m = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
    c = (img * m[..., None])[y0:y1, x0:x1]
    if c.shape[0] < c.shape[1]:
        c = np.rot90(c)
    return cv2.resize(np.ascontiguousarray(c), (W_, H_), interpolation=cv2.INTER_AREA)


def main(base, epochs=8):
    import torchvision
    import color_base
    from fs_eval import color_hot
    import sq_cnn_add as A
    from sklearn.metrics import roc_auc_score, average_precision_score
    d, keys, sel, by = color_base.load()
    HITS = json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json")))
    P = set(A.panels(HITS, sel, by))
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cur, kj = color_hot(S, d, sel, by)
    rng = random.Random(0)
    X = np.zeros((len(keys), H_, W_, 3), np.uint8); lab = np.full(len(keys), -1)
    idx = {x: n for n, x in enumerate(keys)}
    for k in sorted(by):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)
        mask = np.zeros(img.shape[:2], np.uint8)
        for cx, cy, p in HITS.get(k, []):
            cv2.circle(mask, (int(cx), int(cy)), 7, 255, -1)
        # 負例的隨機修補點
        for j in by[k]:
            if (k, j) in P:
                continue
            poly = np.asarray(sel[k][j]["points"], np.float32); x0, y0 = poly.min(0); x1, y1 = poly.max(0)
            for _ in range(rng.choice([1, 2])):
                cv2.circle(mask, (int(rng.uniform(x0 + 4, x1 - 4)), int(rng.uniform(y0 + 4, y1 - 4))), 7, 255, -1)
        img2 = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
        for j in by[k]:
            n = idx[(k, j)]; X[n] = crop(img2, sel[k][j]["points"])
            lab[n] = 1 if (k, j) in P else (0 if (k, j) not in cur else -1)
    img_of = np.array([k for k, j in keys]); tr = np.where(lab >= 0)[0]
    print("正例 %d、負例 %d、目前選片（不訓練）%d" % ((lab == 1).sum(), (lab == 0).sum(), (lab == -1).sum()), flush=True)
    T = lambda a: (torch.tensor(a, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0 - 0.45) / 0.25
    uimg = sorted(set(img_of[tr])); random.Random(1).shuffle(uimg); fold = {k: n % 5 for n, k in enumerate(uimg)}
    oof = np.zeros(len(keys)); pick_avg = np.zeros(len(keys))
    for f in range(5):
        trn = [n for n in tr if fold[img_of[n]] != f]; val = [n for n in tr if fold[img_of[n]] == f]
        pos = [n for n in trn if lab[n] == 1]; neg = [n for n in trn if lab[n] == 0]
        net = torchvision.models.resnet18(weights="IMAGENET1K_V1"); net.fc = nn.Linear(512, 1); net = net.to(dev)
        opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
        steps = epochs * 60; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps)
        net.train()
        for st in range(steps):
            b = rng.sample(pos, min(32, len(pos))) + rng.sample(neg, 96)
            xb = X[b].copy()
            if rng.random() < 0.5: xb = xb[:, :, ::-1]
            if rng.random() < 0.5: xb = xb[:, ::-1]
            x = T(np.ascontiguousarray(xb)).to(dev); y = torch.tensor([1.0 if lab[n] == 1 else 0.0 for n in b], device=dev)
            loss = F.binary_cross_entropy_with_logits(net(x).view(-1), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        def score(ns):
            out = []
            with torch.no_grad():
                for a in range(0, len(ns), 512):
                    xb = X[ns[a:a + 512]]
                    s1 = torch.sigmoid(net(T(xb).to(dev))).view(-1)
                    s2 = torch.sigmoid(net(T(np.ascontiguousarray(xb[:, :, ::-1])).to(dev))).view(-1)
                    out.append(((s1 + s2) / 2).cpu().numpy())
            return np.concatenate(out) if out else np.zeros(0)
        oof[val] = score(val)
        others = np.where(lab == -1)[0]; pick_avg[others] += score(list(others)) / 5
        print("fold %d：AUC %.3f" % (f, roc_auc_score(lab[val], oof[val])), flush=True)
    yt = lab[tr]
    print("CV AUC %.3f AP %.3f" % (roc_auc_score(yt, oof[tr]), average_precision_score(yt, oof[tr])), flush=True)
    s = oof.copy(); s[lab == -1] = pick_avg[lab == -1]
    out = {}
    for (k, j), v in zip(keys, s):
        out.setdefault(k, {})[str(j)] = round(float(v), 6)
    json.dump(out, open(os.path.join(HERE, "pu_cnn_scores.json"), "w"))
    print("目前選片 PU-CNN 中位 %.3f；負例中位 %.4f" % (np.median(s[lab == -1]), np.median(s[lab == 0])), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_PU40_RM50.json"), int(o.get("epochs", 8)))
