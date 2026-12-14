# -*- coding: utf-8 -*-
"""彩色 hotspot：DINOv3 特徵空間交叉擬合自我訓練（= 本機 dino3_self.py，遠端大骨幹版）。
特徵：Ft（彩色測試灰階，同 probe）、Fr（RGB 切圖 224，CLS / 面板內部平均、最大 / 全部平均）。
偽標籤：bundle 的 pos（最終檔彩色 hotspot）/ neg（未選且 mix 名次 > 1400）；邊界不訓練。cfold 5 折交叉擬合，LR C=0.01。
輸出 results/dino3_self_<arch>_<view>_scores.json（view = gray / rgb / both）
用法：python selftrain.py arch=vith [C=0.01]
"""
import os, sys
import numpy as np
import common as K


def auc(y, p):
    order = np.argsort(p); r = np.empty(len(p)); r[order] = np.arange(len(p))
    pos = y == 1; n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)


def main(arch, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Fs = K.all_feats(arch)
    d = K.load_bundle("tkeys", "pos", "neg", "cfold")
    tkeys, pos, neg, fold = d["tkeys"], d["pos"].astype(bool), d["neg"].astype(bool), d["cfold"]
    print("%s 彩色面板 %d：偽正 %d、偽負 %d、邊界不訓練 %d" % (arch, len(tkeys), pos.sum(), neg.sum(), (~pos & ~neg).sum()), flush=True)
    views = {"gray": Fs["Ft"], "rgb": Fs["Fr"], "both": np.concatenate([Fs["Ft"], Fs["Fr"]], 1)}
    for v, Fx in views.items():
        p = np.zeros(len(tkeys))
        for f in range(5):
            tr = (fold != f) & (pos | neg); te = fold == f
            sc = StandardScaler().fit(Fx[tr])
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(sc.transform(Fx[tr]), pos[tr].astype(int))
            p[te] = clf.predict_proba(sc.transform(Fx[te]))[:, 1]
        path = os.path.join(K.RES, "dino3_self_%s_%s_scores.json" % (arch, v))
        K.to_json(tkeys, p, path)
        m = pos | neg
        # 前 900 名（= 偽正數）中有幾個是現有選片；邊界帶（未選、名次 ≤ 1400）進前 900 的數量
        top = np.argsort(-p)[:int(pos.sum())]
        print("%s：偽標籤交叉擬合 AUC %.4f｜前 %d 名中現有選片 %d、邊界帶 %d → %s" % (
            v, auc(pos[m].astype(int), p[m]), len(top), int(pos[top].sum()), int((~pos & ~neg)[top].sum()), os.path.basename(path)), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("arch", "vith"), float(o.get("C", 0.01)))
