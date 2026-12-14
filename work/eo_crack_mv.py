# -*- coding: utf-8 -*-
"""EO crack 的多視角一致性（10/28）。
crack 只有約 54 個 GT：每補對 1 個 / 拿掉 1 個誤報，crack F1 約 +0.009（總分約 +0.002）→ 單位價值最高。
同場地連拍時破裂面板會出現在多個 EO 畫面；若標註跨畫面一致，「有些畫面有 crack、有些沒有」的軌跡就是漏抓 / 誤報候選。
對齊：EO 1920×1080 縮成一半做 SIFT（前景遮罩：主辦單位已把面板外塗黑）+ ratio test + RANSAC 單應性；面板中心投影配對。
用法：python eo_crack_mv.py train     訓練集 G01 / G04 / G07：crack GT 跨畫面一致性
      python eo_crack_mv.py test      測試集：用最終檔 EO 外框建軌跡，列出含 crack 的軌跡 → eo_crack_tracks.json
"""
import csv, glob, json, os, sys, collections
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SC = 0.5


def poly4(p):
    p = np.asarray(p, np.float32)
    return p if len(p) > 2 else np.array([[p[0][0], p[0][1]], [p[1][0], p[0][1]], [p[1][0], p[1][1]], [p[0][0], p[1][1]]], np.float32)


def register(paths, polys, topk=8, min_inl=40):
    """paths {id: 影像路徑}；polys {id: [多邊形（原始座標）]} → [(a, b, [(i, j)...])]。"""
    sift, bf = cv2.SIFT_create(nfeatures=4000), cv2.BFMatcher(cv2.NORM_L2)
    ids = sorted(paths)
    feats, thumbs = {}, {}
    for i in ids:
        g = cv2.imdecode(np.fromfile(paths[i], np.uint8), 0)
        g = cv2.resize(g, None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
        feats[i] = sift.detectAndCompute(g, (g > 20).astype(np.uint8) * 255)
        t = cv2.resize(g, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        thumbs[i] = (t - t.mean()) / (t.std() + 1e-6)
    T = np.stack([thumbs[i] for i in ids]); sim = T @ T.T / T.shape[1]; np.fill_diagonal(sim, -9)
    pairs = []
    for a in range(len(ids)):
        for b in np.argsort(-sim[a])[:topk]:
            ia, ib = ids[a], ids[b]
            if b < a and ia in [x for x in ids[b:b + 1]]:
                pass
            (pa, da), (pb, db) = feats[ia], feats[ib]
            if da is None or db is None or len(pa) < 50 or len(pb) < 50:
                continue
            m = [x for x, y in bf.knnMatch(da, db, k=2) if x.distance < 0.75 * y.distance]
            if len(m) < min_inl:
                continue
            A = np.float32([pa[x.queryIdx].pt for x in m]) / SC; B = np.float32([pb[x.trainIdx].pt for x in m]) / SC
            Hm, inl = cv2.findHomography(A, B, cv2.RANSAC, 6.0)
            if Hm is None or inl.sum() < min_inl or inl.mean() < 0.3:
                continue
            ca = np.array([cv2.minAreaRect(poly4(p))[0] for p in polys[ia]], np.float32)
            cb = np.array([cv2.minAreaRect(poly4(p))[0] for p in polys[ib]], np.float32)
            if not len(ca) or not len(cb):
                continue
            sb = np.median([min(cv2.minAreaRect(poly4(p))[1]) for p in polys[ib]])
            proj = cv2.perspectiveTransform(ca.reshape(-1, 1, 2), Hm).reshape(-1, 2)
            dd = np.linalg.norm(proj[:, None] - cb[None], axis=2); j = dd.argmin(1)
            ok = dd[np.arange(len(j)), j] < 0.35 * sb
            corr = [(int(i), int(j[i])) for i in np.where(ok)[0]]
            if len(corr) >= 5:
                pairs.append((ia, ib, corr, int(inl.sum())))
    return pairs


def tracks(pairs):
    par = {}

    def f(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b, corr, _ in pairs:
        for i, j in corr:
            par[f((a, i))] = f((b, j))
    tr = collections.defaultdict(list)
    for x in list(par):
        tr[f(x)].append(x)
    return list(tr.values())


def run_train():
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    src = os.path.join(ROOT, "9_16_train_set", "train", "EO")
    for g in ("G01", "G04", "G07"):
        ids = [i for i in sorted(grp) if grp[i] == g]
        paths = {i: glob.glob(os.path.join(src, "image", i + ".*"))[0] for i in ids}
        shapes = {i: [s for s in json.load(open(os.path.join(src, "label", i + ".json"), encoding="utf-8"))["shapes"] if len(s["points"]) >= 2] for i in ids}
        pairs = register(paths, {i: [s["points"] for s in shapes[i]] for i in ids})
        both = one = 0
        for a, b, corr, _ in pairs:
            for i, j in corr:
                la, lb = shapes[a][i]["label"] == "crack", shapes[b][j]["label"] == "crack"
                both += la and lb; one += la != lb
        T = tracks(pairs)
        ct = [t for t in T if any(shapes[k][i]["label"] == "crack" for k, i in t)]
        mixed = [t for t in ct if not all(shapes[k][i]["label"] == "crack" for k, i in t)]
        print("%s：%d 張、對齊 %d 組；crack 連結 兩邊都是 %d、只有一邊 %d；含 crack 軌跡 %d 條（矛盾 %d）；crack 畫面 %d" % (
            g, len(ids), len(pairs), both, one, len(ct), len(mixed), sum(any(s["label"] == "crack" for s in shapes[i]) for i in ids)))
        for t in mixed[:6]:
            print("   矛盾軌跡：", sorted([(k, shapes[k][i]["label"][:3]) for k, i in t])[:12])


def run_test():
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_fg_strip_or_dense_trk.json"), encoding="utf-8"))
    eo = sorted(k for k in S if "/EO/" in k)
    paths = {k: os.path.join(ROOT, "9_30_test_set", *k.split("/")) for k in eo}
    idx = {k: [i for i, o in enumerate(S[k]) if o["label"] in ("solar_panel", "crack")] for k in eo}
    pairs = register(paths, {k: [S[k][i]["points"] for i in idx[k]] for k in eo})
    pairs = [(a, b, [(idx[a][i], idx[b][j]) for i, j in corr], n) for a, b, corr, n in pairs]   # 換回提交檔物件索引
    T = tracks(pairs)
    ct = [t for t in T if any(S[k][i]["label"] == "crack" for k, i in t)]
    print("測試 EO %d 張、對齊 %d 組、軌跡 %d 條；含 crack 軌跡 %d 條" % (len(eo), len(pairs), len(T), len(ct)))
    out = []
    for t in sorted(ct, key=len, reverse=True):
        lab = [S[k][i]["label"] for k, i in t]
        out.append([[k, i, S[k][i]["label"]] for k, i in sorted(t)])
        print("  crack %2d / %2d 個視角：%s" % (lab.count("crack"), len(t),
              " ".join("%s%s" % (k.split("/")[-1][5:-4], "*" if S[k][i]["label"] == "crack" else "") for k, i in sorted(t))))
    singles = [(k, i) for k in eo for i, o in enumerate(S[k]) if o["label"] == "crack" and not any((k, i) in t for t in ct)]
    print("沒有對到其他畫面的 crack：%d 個" % len(singles))
    json.dump({"pairs": [[a, b, corr, n] for a, b, corr, n in pairs], "crack_tracks": out},
              open(os.path.join(HERE, "eo_crack_tracks.json"), "w", encoding="utf-8"))


if __name__ == "__main__":
    run_train() if sys.argv[1] == "train" else run_test()
