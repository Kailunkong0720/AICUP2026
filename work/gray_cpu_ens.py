# -*- coding: utf-8 -*-
"""在 CPU 上替測試集「灰階 IR 面板」算分類器平均分數（GPU 讓給 Qwen3.8 時用）。
多場景驗證：ConvNeXt-Small 在 G04 近拍 0.862、22k 只有 0.475 → 灰階測試圖（每張中位數 12 片，偏近拍）可能適合 Small。
用法：python gray_cpu_ens.py all_cnxs_lr3_s0,all_cnxs_lr3_s1,all_cnxs_lr3_s2,all_cnxs_lr3_s3 field=hot_small4
"""
import json, os, sys
import numpy as np
import torch
import hotspot_cls as H

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(names, field, rank=False):
    torch.set_num_threads(max(1, os.cpu_count() - 2))
    path = os.path.join(HERE, "preds_test_tta.json")
    d = json.load(open(path, encoding="utf-8"))
    keys = [k for k, v in d.items() if "/IR/" in k and v and any("hot" in o and not o.get("color") for o in v)]
    X, where = [], []
    H.set_crop(*H.crop_of(names[0])); H.set_margin(H.margin_of(names[0]))
    for k in keys:
        v = [o for o in d[k] if "hot" in o and not o.get("color")]
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        med, std = H.image_stats(gray, [o["points"] for o in d[k] if "hot" in o])
        X += [H.make_input(gray, o["points"], med, std) for o in v]
        where += [(k, j) for j, o in enumerate(d[k]) if "hot" in o and not o.get("color")]
    X = np.stack(X)
    preds = []
    for n in names:
        m = H.build_model(H.arch_of(n))
        m.load_state_dict(torch.load(os.path.join(HERE, "runs", "hotspot_cls_%s.pt" % n), map_location="cpu"))
        preds.append(H.predict(m.eval(), X))
        print("predicted", n, flush=True)
    if rank:
        # 排名平均：三場景驗證中「22k lr1e-4+增強 + Small lr1e-4」從 0.799 → 0.850（模型輸出過度自信，機率平均會被極端值主導）
        from mix_scores import pct_rank
        preds = [pct_rank(p) for p in preds]
    avg = np.mean(preds, 0)
    # 先存成旁邊的檔案（Qwen3.8 評分程式結束時會整份寫回 preds_test_tta.json，直接寫進去會被蓋掉），
    # 等沒有其他程式在寫的時候再用 merge_side.py 合併
    side = {"field": field, "values": [[k, j, round(float(s), 5)] for (k, j), s in zip(where, avg)]}
    json.dump(side, open(os.path.join(HERE, "side_%s.json" % field), "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote side_%s.json for %d gray panels" % (field, len(where)))


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1].split(","), opts.get("field", "hot_small4"), opts.get("rank") == "1")
