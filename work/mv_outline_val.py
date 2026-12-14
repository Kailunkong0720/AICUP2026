# -*- coding: utf-8 -*-
"""多視角外框融合的離線驗證（11/13 晚）。
來源：LoViF 2026 去雨滴 + 去反射挑戰（arXiv 2608.22723）：GIST-IVL / AIIA-Lab / ULR 把同一場景的多張觀測一起用，
主辦單位改成單張推論重排後名次各掉 2 名 → 多觀測融合是該賽實測最大的增益。
對應到我們：同一片實體面板在連拍的多張圖都有外框；每張圖各自修正時，「看這張圖的雜訊」造成的角點誤差在不同視角間獨立，
把其他視角修正後的外框用單應性投影回來一起平均，就能降低這部分誤差（標註本身的誤差降不了）。

驗證（沒看過的場地，模型訓練時不含該場地 GT）：IR G04（近拍）_spxG04、IR G02（密集）_spxG02、EO G04 _spxG04b。
起始外框 = GT + 和訓練相同分布的隨機擾動（固定 seed）→ 四角模型修正 → 單張 vs 多視角融合；以官方 TIoU（和 quad_refine.val 同算法）計分。
對齊：同場地 SIFT + RANSAC 單應性（同 mv_train_check.register），面板對應用 GT 中心投影；
  refit：再用兩張圖「修正後」對應面板的四角重新估單應性（最小平方，消掉 SIFT 對齊的整體偏差，只留每片面板各自的雜訊去平均）。
融合：自己權重 1、每個其他視角權重 w（0.5 / 1）；三個以上視角另測中位數。
用法：python mv_outline_val.py mod=IR grp=G04 tags=_spxG04 [seed=0] [max=0]
"""
import os, sys, json, itertools
import numpy as np
import cv2
import quad_refine as Q
import official_metric as Mt

PERM4 = [list(p) for p in itertools.permutations(range(4))]


def load_gt(mod, i):
    d = json.load(open(os.path.join(Q.TRAIN, mod, "label", i + ".json"), encoding="utf-8"))
    q = [np.asarray(s["points"], np.float64) for s in d["shapes"] if s["label"] != "crack" and len(s["points"]) == 4]
    return [x for x in q if cv2.contourArea(x.astype(np.float32)) > 20]


def register(mod, ids, gt, topk=8):
    """同 mv_train_check.register，但回傳單應性 H（A → B）；面板對應用 GT 中心（測試時改用外框中心）。"""
    sift, bf = cv2.SIFT_create(nfeatures=3000), cv2.BFMatcher(cv2.NORM_L2)
    feats, thumbs = {}, {}
    for i in ids:
        g = cv2.imdecode(np.fromfile(os.path.join(Q.TRAIN, mod, "image", i + ".jpg"), np.uint8), 0)
        feats[i] = sift.detectAndCompute(g, (g > 20).astype(np.uint8) * 255)
        t = cv2.resize(g, (64, 51), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        thumbs[i] = (t - t.mean()) / (t.std() + 1e-6)
    T = np.stack([thumbs[i] for i in ids]); sim = T @ T.T / T.shape[1]; np.fill_diagonal(sim, -9)
    pairs, seen = [], set()
    for a in range(len(ids)):
        for b in np.argsort(-sim[a])[:topk]:
            key = (min(a, b), max(a, b))
            if key in seen:
                continue
            seen.add(key)
            ia, ib = ids[key[0]], ids[key[1]]
            (pa, da), (pb, db) = feats[ia], feats[ib]
            if da is None or db is None or len(pa) < 30 or len(pb) < 30:
                continue
            m = [x for x, y in bf.knnMatch(da, db, k=2) if x.distance < 0.75 * y.distance]
            if len(m) < 25:
                continue
            A = np.float32([pa[x.queryIdx].pt for x in m]); B = np.float32([pb[x.trainIdx].pt for x in m])
            Hm, inl = cv2.findHomography(A, B, cv2.RANSAC, 3.0)
            if Hm is None or inl.sum() < 25 or inl.mean() < 0.3:
                continue
            ca = np.array([cv2.minAreaRect(q.astype(np.float32))[0] for q in gt[ia]], np.float32)
            cb = np.array([cv2.minAreaRect(q.astype(np.float32))[0] for q in gt[ib]], np.float32)
            sb = np.median([min(cv2.minAreaRect(q.astype(np.float32))[1]) for q in gt[ib]])
            proj = cv2.perspectiveTransform(ca.reshape(-1, 1, 2), Hm).reshape(-1, 2)
            d = np.linalg.norm(proj[:, None] - cb[None], axis=2); j = d.argmin(1)
            ok = d[np.arange(len(j)), j] < 0.35 * sb
            corr = [(int(k), int(j[k])) for k in np.where(ok)[0]]
            if len(corr) >= 5:
                pairs.append((ia, ib, Hm, corr))
    return pairs


def hmap(H, q):
    return cv2.perspectiveTransform(np.asarray(q, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)


def align(q, ref):
    """四角順序對齊到 ref（各圖的座標框可能差一個翻轉 / 旋轉）。"""
    p = min(PERM4, key=lambda p: np.abs(q[p] - ref).sum())
    return q[p]


def main(mod, grp, tags, seed=0, mx=0):
    g = Q.groups()
    ids = sorted(i for i in g if g[i] == grp and os.path.exists(os.path.join(Q.TRAIN, mod, "label", i + ".json")))
    gt = {i: load_gt(mod, i) for i in ids}
    ids = [i for i in ids if len(gt[i]) >= 1]
    if mx:
        ids = ids[:mx]
    rng = np.random.default_rng(seed)
    nets = [Q.load_net(mod, t) for t in tags.split(",")]
    ref = {}
    for n, i in enumerate(ids):
        img = Q.imread(os.path.join(Q.TRAIN, mod, "image", i + ".jpg"))
        st = [Q.perturb(q, rng) for q in gt[i]]
        rs = [Q.refine(net, img, st) for net in nets]
        ref[i] = [sum(r[k] for r in rs) / len(rs) for k in range(len(st))]
    print("%s %s：%d 張、%d 片，修正完成（%s）" % (mod, grp, len(ids), sum(len(gt[i]) for i in ids), tags), flush=True)
    pairs = register(mod, ids, gt)
    # views[(i, a)] = 其他視角投影回 i 圖的四角（sift / refit 兩種單應性）
    views = {"sift": {}, "refit": {}, "local": {}}
    for ia, ib, H, corr in pairs:
        Hi = np.linalg.inv(H)
        for (src, dst, Hsd, cc) in ((ib, ia, Hi, [(b, a) for a, b in corr]), (ia, ib, H, corr)):
            # cc：(src 面板, dst 面板)；Hsd：src → dst
            # 對應點：src 四角（依投影後最接近 dst 四角的順序排好）↔ dst 四角；再用「修正後」四角最小平方重估單應性 src → dst
            srcpts, dstpts = [], []
            for s_, d_ in cc:
                q = np.asarray(ref[src][s_], np.float64); mq = hmap(Hsd, q)
                p = min(PERM4, key=lambda p: np.abs(mq[p] - ref[dst][d_]).sum())
                srcpts.append(q[p]); dstpts.append(ref[dst][d_])
            Hr, _ = cv2.findHomography(np.concatenate(srcpts).astype(np.float32), np.concatenate(dstpts).astype(np.float32), 0)
            for (s_, d_), q in zip(cc, srcpts):
                views["sift"].setdefault((dst, d_), []).append(hmap(Hsd, q))
                if Hr is not None:
                    views["refit"].setdefault((dst, d_), []).append(hmap(Hr, q))
            # local：每片面板只用「最近 8 片其他對應面板」的四角估局部單應性（不含自己，避免拉回自己；吸收鏡頭變形）
            S_ = np.stack(srcpts); D_ = np.stack(dstpts); cen = D_.mean(1)
            for t, (s_, d_) in enumerate(cc):
                dd = np.linalg.norm(cen - cen[t], axis=1); dd[t] = np.inf
                nb = np.argsort(dd)[:8]
                nb = nb[np.isfinite(dd[nb])]
                if len(nb) < 4:
                    continue
                Hl, _ = cv2.findHomography(S_[nb].reshape(-1, 2).astype(np.float32), D_[nb].reshape(-1, 2).astype(np.float32), 0)
                if Hl is not None:
                    views["local"].setdefault((dst, d_), []).append(hmap(Hl, S_[t]))
    npan = sum(len(gt[i]) for i in ids)
    cov = len(views["sift"]) / max(npan, 1)
    nv = np.mean([len(v) for v in views["sift"].values()]) if views["sift"] else 0
    print("對齊配對 %d 組；有其他視角的面板 %.0f%%（平均 %.1f 個其他視角）" % (len(pairs), 100 * cov, nv), flush=True)

    acc = {}

    def add(key, i, P):
        r, s = Mt.tiou_image([Mt.to_poly(p.tolist()) for p in P], [Mt.to_poly(q.tolist()) for q in gt[i]])
        a = acc.setdefault(key, np.zeros(4)); a += [r, s, len(gt[i]), len(P)]

    for i in ids:
        add("single", i, [np.asarray(q) for q in ref[i]])
        for hk in ("sift", "refit", "local"):
            for w in (0.25, 0.5, 1.0):
                P = []
                for a, q in enumerate(ref[i]):
                    v = views[hk].get((i, a), [])
                    P.append((np.asarray(q) + w * sum(v)) / (1 + w * len(v)) if v else np.asarray(q))
                add("%s_w%.1f" % (hk, w), i, P)
            P = []
            for a, q in enumerate(ref[i]):
                v = views[hk].get((i, a), [])
                P.append(np.median(np.stack([np.asarray(q)] + v), 0) if len(v) >= 2 else ((np.asarray(q) + v[0]) / 2 if v else np.asarray(q)))
            add("%s_med" % hk, i, P)
            # 診斷：只用其他視角（不含自己）的平均 → 對齊誤差有多大
            add("%s_only" % hk, i, [sum(views[hk][(i, a)]) / len(views[hk][(i, a)]) if views[hk].get((i, a)) else np.asarray(q) for a, q in enumerate(ref[i])])

    def f1(a):
        R, Sm, nG, nP = a
        r, p = R / nG, Sm / nP
        return 2 * r * p / (r + p)
    for k in ["single"] + sorted(k for k in acc if k != "single"):
        print("  %-11s %.4f" % (k, f1(acc[k])), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["mod"], o["grp"], o["tags"], int(o.get("seed", 0)), int(o.get("max", 0)))
