# -*- coding: utf-8 -*-
"""灰階依面板數切換分類器 → 測試集欄位與候選檔（10/22）。

驗證（gray_adapt.py）：面板數 ≥ 60 的影像用「現行 2/3 + 外擴 30% 模型 1/3」→ 三場景 F1 0.799 → 0.809（遠拍 0.951 → 0.997）。
測試集：hot_gbest8 = 現行 8 模型、hot_m30_4 = 外擴 4 模型（全資料）。
  hot_gad  = 密集圖用 2/3 × hot_gbest8 + 1/3 × hot_m30_4，其他圖 = hot_gbest8（名額可能在密集 / 其他圖之間移動）
  hot_gadq = 保守版：密集圖內依新分數重新排序，但沿用該組原本的 hot_gbest8 分數值（分位數對應）
             → 密集圖分到的名額與主版本相同，只改變「密集圖裡選哪幾片」（正好是遠拍場景驗證過的部分）
用法：python gray_adapt_build.py [T=60]
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main(T=60):
    p = os.path.join(HERE, "preds_test_tta.json")
    d = json.load(open(p, encoding="utf-8"))
    pairs = [(k, o) for k, v in d.items() if "/IR/" in k for o in v if "hot" in o and not o.get("color")]
    n_img = {}
    for k, _ in pairs:
        n_img[k] = n_img.get(k, 0) + 1
    # 偵測信心 < 0.5 的面板不重新排序（主版本 1,022 個 hotspot 最低 conf 0.625；test_594 #78 conf 0.403 只有外擴模型給高分）
    dense = np.array([n_img[k] >= T and o["conf"] >= 0.5 for k, o in pairs])
    g = np.array([o["hot_gbest8"] for _, o in pairs])
    m = np.array([o["hot_m30_4"] for _, o in pairs])
    mix = np.where(dense, 2 / 3 * g + 1 / 3 * m, g)
    q = g.copy()
    idx = np.where(dense)[0]
    q[idx[np.argsort(-mix[idx])]] = np.sort(g[idx])[::-1]
    for (k, o), a, b in zip(pairs, mix, q):
        o["hot_gad"] = round(float(a), 6)
        o["hot_gadq"] = round(float(b), 6)
    tmp = p + ".tmp"
    json.dump(d, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(tmp, p)
    print("灰階面板 %d 片，其中密集圖（≥%d 片）%d 張 / %d 片；hot_gbest8 與 hot_m30_4 相關 %.3f（密集圖內 %.3f）" % (
        len(pairs), T, len({k for k, _ in pairs if n_img[k] >= T}), dense.sum(),
        np.corrcoef(g, m)[0, 1], np.corrcoef(g[dense], m[dense])[0, 1]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("T", 60)))
