# -*- coding: utf-8 -*-
"""灰階 IR 依場地分群的目視檢查表（10/28）。
縮圖相關係數做階層式分群（同場地連拍畫面很像）→ 每群取 2 張代表圖：紅框 = 已選 hotspot、黃框 = 方向修正後
分類器分數（hot_gbest8 / hot_gbest8o 取大）最高的未選面板（標分數）。輸出 tools/scene_*.jpg，每張 8 個場地。
用法：python scene_review.py [group=close|dense] [thr=0.6]
"""
import json, os, sys
import numpy as np
import cv2
from p790_quota import match

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(group, thr):
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_fg_strip_or_dense_trk.json"), encoding="utf-8"))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    o8 = {(k, j): b for k, j, a, b, fl in json.load(open(os.path.join(HERE, "side_hot_gbest8o.json"), encoding="utf-8"))["values"]}
    keys = []
    for k, v in sorted(S.items()):
        if "/IR/" not in k or any(o.get("color") for o in d.get(k, [])):
            continue
        n = sum(1 for o in v if o["label"] in ("solar_panel", "hotspot"))
        if (n >= 60) == (group == "dense"):
            keys.append(k)
    imgs = {k: cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1) for k in keys}
    T = np.stack([cv2.resize(cv2.cvtColor(imgs[k], cv2.COLOR_BGR2GRAY), (40, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for k in keys])
    T = (T - T.mean(1, keepdims=True)) / (T.std(1, keepdims=True) + 1e-6)
    sim = T @ T.T / T.shape[1]
    # 簡單的貪婪分群：依序把每張圖放進第一個代表相似度 ≥ thr 的群
    reps, members = [], []
    for i in range(len(keys)):
        for c, r in enumerate(reps):
            if sim[i, r] >= thr:
                members[c].append(i); break
        else:
            reps.append(i); members.append([i])
    order = sorted(range(len(reps)), key=lambda c: -len(members[c]))
    print("%s：%d 張 → %d 群" % (group, len(keys), len(reps)))
    tiles = []
    for c in order:
        mem = members[c]
        nh = sum(any(o["label"] == "hotspot" for o in S[keys[i]]) for i in mem)
        for i in mem[:2]:
            k = keys[i]; img = imgs[k].copy(); v = S[k]
            js = [j for j, o in enumerate(d[k]) if "hot" in o]
            ix = [t for t, o in enumerate(v) if o["label"] in ("solar_panel", "hotspot")]
            m = {ix[a]: js[b] for a, b in match([v[t] for t in ix], [d[k][j]["points"] for j in js]).items()}
            best, bs = None, -1
            for t in ix:
                if v[t]["label"] == "hotspot":
                    cv2.polylines(img, [np.array(v[t]["points"], np.int32)], True, (0, 0, 255), 2)
                elif t in m:
                    s = max(d[k][m[t]].get("hot_gbest8", 0), o8.get((k, m[t]), 0))
                    if s > bs:
                        best, bs = t, s
            if best is not None:
                p = np.array(v[best]["points"], np.int32)
                cv2.polylines(img, [p], True, (0, 255, 255), 2)
                cv2.putText(img, "%.2f" % bs, tuple(p.mean(0).astype(int)), 0, 0.7, (0, 255, 255), 2)
            img = cv2.resize(img, (320, 256))
            cv2.putText(img, "c%d n=%d hot=%d %s" % (c, len(mem), nh, k[-8:-4]), (4, 16), 0, 0.45, (255, 255, 0), 1)
            tiles.append(img)
    for s in range(0, len(tiles), 8):
        t = tiles[s:s + 8] + [np.zeros_like(tiles[0])] * (8 - len(tiles[s:s + 8]))
        cv2.imencode(".jpg", np.vstack([np.hstack(t[:4]), np.hstack(t[4:])]))[1].tofile(
            os.path.join(HERE, "tools", "scene_%s_%02d.jpg" % (group, s // 8)))
    json.dump({keys[r]: [keys[i] for i in members[c]] for c, r in enumerate(reps)}, open(os.path.join(HERE, "scene_%s.json" % group), "w"))
    print("寫出 %d 張檢查表" % ((len(tiles) + 7) // 8))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("group", "close"), float(o.get("thr", 0.6)))
