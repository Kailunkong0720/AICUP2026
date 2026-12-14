# -*- coding: utf-8 -*-
"""把訓練圖依「場景」分組，給 GroupKFold 用。

同一段影片的連續畫面幾乎一樣，若被分到 train 和 val 兩邊，驗證分數會虛高。
做法：每張 EO / IR 圖縮成小灰階圖當特徵，相似度高於門檻的圖用 union-find 併成同一組。
輸出 groups.json {train_id: group_id}，並印出 test 對 train 的最近鄰相似度，判斷測試集是不是新場景。
"""
import glob, json, os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SIM_THR = 0.90


def feats(paths):
    out = []
    for p in paths:
        a = np.asarray(Image.open(p).convert("L").resize((48, 32)), dtype=np.float32).ravel()
        a = (a - a.mean()) / (a.std() + 1e-6)
        out.append(a / np.linalg.norm(a))
    return np.stack(out)


def load(split):
    base = os.path.join(ROOT, "9_16_train_set" if split == "train" else "9_30_test_set", split)
    ids = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(base, "EO", "image", "*.jpg")))
    eo = feats([os.path.join(base, "EO", "image", i + ".jpg") for i in ids])
    ir = feats([os.path.join(base, "IR", "image", i + ".jpg") for i in ids])
    return ids, eo, ir


def main():
    tr_ids, tr_eo, tr_ir = load("train")
    # EO 和 IR 任一模態很像就視為同場景
    sim = np.maximum(tr_eo @ tr_eo.T, tr_ir @ tr_ir.T)
    n = len(tr_ids)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in zip(*np.where(np.triu(sim, 1) > SIM_THR)):
        parent[find(i)] = find(j)
    roots = {}
    groups = {tr_ids[i]: roots.setdefault(find(i), len(roots)) for i in range(n)}
    sizes = np.bincount(list(groups.values()))
    print("train %d 張 -> %d 組；組大小 max %d, median %d, 單張組 %d"
          % (n, len(sizes), sizes.max(), np.median(sizes), (sizes == 1).sum()))
    print("最大的 10 組：", sorted(sizes, reverse=True)[:10])
    json.dump(groups, open(os.path.join(HERE, "groups.json"), "w"), indent=0)

    te_ids, te_eo, te_ir = load("test")
    for name, a, b in (("EO", te_eo, tr_eo), ("IR", te_ir, tr_ir)):
        nn = (a @ b.T).max(1)
        print("%s test->train 最近鄰相似度：median %.3f, >%.2f 的比例 %.1f%%"
              % (name, np.median(nn), SIM_THR, 100 * (nn > SIM_THR).mean()))
    # 對照：train 內部（排除自己）
    for name, a in (("EO", tr_eo), ("IR", tr_ir)):
        s = a @ a.T
        np.fill_diagonal(s, -1)
        print("%s train->train 最近鄰相似度：median %.3f" % (name, np.median(s.max(1))))


if __name__ == "__main__":
    main()
