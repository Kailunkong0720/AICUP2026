# -*- coding: utf-8 -*-
"""多層特徵 probe：大骨幹的最後一層偏語意，hotspot 是低階熱分布 → 看中間層是否更好（11/25 晚，遠端加做）。
每個選定的 block 輸出都過最後的 norm，再取 dino3_probe 同款 [CLS、patch 平均、patch 最大、最熱 patch] + 4 個亮度純量 ×10。
先逐層各自做 probe（C 掃 {0.0001, 0.0003, 0.001, 0.003}），再把最好的兩、三層串接。
輸出 results/probe_ml_<arch>.txt（逐層表）；最佳組合若勝過最後一層 → results/dino3_probe_<arch>_ml_scores.json
用法：python probe_ml.py arch=vith [layers=0.5,0.625,0.75,0.875,1.0]
"""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import common as K


def ml_feats(model, X, layers, bs=256):
    caps = {}
    hs = [model.blocks[i].register_forward_hook(lambda m, inp, out, i=i: caps.__setitem__(i, out)) for i in layers]
    outs = {i: [] for i in layers}
    try:
        with torch.no_grad():
            for b in range(0, len(X), bs):
                x = torch.from_numpy(np.asarray(X[b:b + bs], np.float32)).cuda()
                g = x[:, 2:3].clamp(0, 1)
                g2 = F.interpolate(g, scale_factor=2, mode="bilinear", align_corners=False)
                img = (g2.repeat(1, 3, 1, 1) - K.MEAN.cuda()) / K.STD.cuda()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    model.forward_features(img)
                    tt = {i: model.norm(caps[i]).float() for i in layers}
                heat = F.avg_pool2d(g2, 16).flatten(1).argmax(1)
                sc = torch.stack([x[:, 0].mean((1, 2)), x[:, 0].amax((1, 2)), x[:, 1].amax((1, 2)),
                                  torch.quantile(x[:, 1].flatten(1), 0.98, dim=1)], 1) * 10
                npre = model.num_prefix_tokens
                for i in layers:
                    t = tt[i]; cls, pt = t[:, 0], t[:, npre:]
                    hot = pt[torch.arange(len(pt)), heat]
                    outs[i].append(torch.cat([cls, pt.mean(1), pt.amax(1), hot, sc], 1).cpu().numpy().astype(np.float32))
    finally:
        for h in hs:
            h.remove()
    return {i: np.concatenate(v) for i, v in outs.items()}


def main(arch, fracs):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import average_precision_score as AP
    from joblib import Parallel, delayed
    t0 = time.time()
    d = K.load_bundle("Xg", "Xc", "Xt", "y", "grp", "tkeys")
    y, grp = d["y"].astype(int), d["grp"]
    path = os.path.join(K.FEAT, "%s_ml.npz" % arch)
    if os.path.exists(path):
        z = np.load(path); layers = [int(k[2:]) for k in z.files if k.startswith("g_")]
        Fg = {i: z["g_%d" % i] for i in layers}; Fc = {i: z["c_%d" % i] for i in layers}; Ft = {i: z["t_%d" % i] for i in layers}
    else:
        m = K.make_model(arch); L = len(m.blocks)
        layers = sorted({min(L - 1, max(0, int(round(f * L)) - 1)) for f in fracs})
        bs = 64 if arch == "vit7b" else 256
        Fg = ml_feats(m, d["Xg"], layers, bs); Fc = ml_feats(m, d["Xc"], layers, bs); Ft = ml_feats(m, d["Xt"], layers, bs)
        np.savez(path, **{"%s_%d" % (p, i): A[i] for p, A in (("g", Fg), ("c", Fc), ("t", Ft)) for i in layers})
        del m; torch.cuda.empty_cache()
    print("%s 層 %s（block 索引，0 起算）特徵 %.0f s" % (arch, layers, time.time() - t0), flush=True)
    va = grp == "G04"; tr = ~va; n = int(y[va].sum())

    def cat(key):
        return np.concatenate([Fg[k] for k in key], 1), np.concatenate([Fc[k] for k in key], 1)

    def run(key, A, B, C):           # 陣列當參數傳 → joblib 自動 memmap，不會每個工作都複製一份
        sc = StandardScaler().fit(np.concatenate([A[tr], B[tr]]))
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(sc.transform(np.concatenate([A[tr], B[tr]])), np.concatenate([y[tr], y[tr]]))
        r = [key, C]
        for F_ in (A[va], B[va]):
            p = clf.predict_proba(sc.transform(F_))[:, 1]
            r += [AP(y[va], p), int(y[va][np.argsort(-p)[:n]].sum())]
        return r

    Cs = [0.0001, 0.0003, 0.001, 0.003]
    rows = Parallel(n_jobs=10)(delayed(run)((i,), Fg[i], Fc[i], C) for i in layers for C in Cs)
    lines = []
    for i in layers:
        rr = [r for r in rows if r[0] == (i,)]; b = max(rr, key=lambda r: r[4])
        lines.append("block %2d｜最佳 C=%g｜灰階 AP %.3f 命中 %d｜上色 AP %.3f 命中 %d｜各 C 上色 AP %s" % (
            i, b[1], b[2], b[3], b[4], b[5], " ".join("%.3f" % r[4] for r in rr)))
        print(lines[-1], flush=True)
    best_layer = {i: max([r for r in rows if r[0] == (i,)], key=lambda r: r[4]) for i in layers}
    top = sorted(layers, key=lambda i: -best_layer[i][4])
    combos = [tuple(sorted(top[:2])), tuple(sorted(top[:3]))]
    rows2 = []
    for cb in combos:
        A, B = cat(cb)
        rows2 += Parallel(n_jobs=4)(delayed(run)(cb, A, B, C) for C in Cs)
    for cb in combos:
        rr = [r for r in rows2 if r[0] == cb]; b = max(rr, key=lambda r: r[4])
        lines.append("串接 %s｜最佳 C=%g｜灰階 AP %.3f 命中 %d｜上色 AP %.3f 命中 %d" % (cb, b[1], b[2], b[3], b[4], b[5]))
        print(lines[-1], flush=True)
    allr = rows + rows2; b = max(allr, key=lambda r: r[4]); last = best_layer[layers[-1]]
    lines.append("整體最佳：%s C=%g 上色 AP %.3f 命中 %d（最後一層 %.3f / %d）" % (b[0], b[1], b[4], b[5], last[4], last[5]))
    print(lines[-1], flush=True)
    open(os.path.join(K.RES, "probe_ml_%s.txt" % arch), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    if b[4] > last[4] + 0.005:
        key, C = b[0], b[1]
        A = np.concatenate([np.concatenate([Fg[k] for k in key], 1), np.concatenate([Fc[k] for k in key], 1)])
        sc = StandardScaler().fit(A)
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(sc.transform(A), np.concatenate([y, y]))
        p = clf.predict_proba(sc.transform(np.concatenate([Ft[k] for k in key], 1)))[:, 1]
        out = os.path.join(K.RES, "dino3_probe_%s_ml_scores.json" % arch)
        print("→ %s（層 %s、C=%g，%d 片，%.0f s）" % (out, key, C, K.to_json(d["tkeys"], p, out), time.time() - t0), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("arch", "vith"), [float(f) for f in o.get("layers", "0.5,0.625,0.75,0.875,1.0").split(",")])
