# -*- coding: utf-8 -*-
"""省記憶體版「全資料重擬合 + 對彩色測試面板打分」（11/25，7B 用）。
原因：遠端容器記憶體上限 40 GB；probe.py 的全資料重擬合在 7B（53,402 × 16,388）時，sklearn lbfgs 強制轉 float64 並多次複製 → OOM（dmesg anon-rss 40.8 GB）。
做法（數學上等同 probe.py：StandardScaler(ddof=0) + LR(C, balanced, max_iter 3000)）：
  直接配置一份 float64 C-order 矩陣，分塊填入 Fg / Fc 並就地標準化 → LR 不會再複製；測試特徵分塊標準化後打分。
用法：python refit.py arch=vit7b C=0.001 [name=conan_probe_vit7b]
輸出 results/<name>_scores.json
"""
import os, sys, time
import numpy as np
import common as K


def main(arch, C, name):
    from sklearn.linear_model import LogisticRegression
    t0 = time.time()
    z = np.load(os.path.join(K.FEAT, "%s.npz" % arch))
    d = K.load_bundle("y", "tkeys")
    y = d["y"].astype(int)
    Fg = z["Fg"]; n, D = Fg.shape
    X = np.empty((2 * n, D), np.float64)
    X[:n] = Fg; del Fg
    X[n:] = z["Fc"]
    mean = X.mean(0); X -= mean
    ss = np.zeros(D)                                  # 分塊算平方和（避免 X**2 整份複製）
    for b in range(0, 2 * n, 4096):
        ss += (X[b:b + 4096] ** 2).sum(0)
    scale = np.sqrt(ss / (2 * n)); scale[scale == 0] = 1.0
    X /= scale
    print("%s 標準化完成 %s（%.0f s）" % (arch, X.shape, time.time() - t0), flush=True)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(X, np.concatenate([y, y]))
    print("LR 完成（迭代 %d，%.0f s）" % (int(clf.n_iter_[0]), time.time() - t0), flush=True)
    del X
    Ft = z["Ft"]; p = np.empty(len(Ft))
    for b in range(0, len(Ft), 4096):
        p[b:b + 4096] = clf.predict_proba((Ft[b:b + 4096].astype(np.float64) - mean) / scale)[:, 1]
    path = os.path.join(K.RES, "%s_scores.json" % name)
    print("→ %s（C=%g，%d 片，%.0f s）" % (path, C, K.to_json(d["tkeys"], p, path), time.time() - t0), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    a = o.get("arch", "vit7b")
    main(a, float(o.get("C", 0.001)), o.get("name", "conan_probe_%s" % a))
