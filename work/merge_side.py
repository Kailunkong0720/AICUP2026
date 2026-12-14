# -*- coding: utf-8 -*-
"""把 side_<欄位>.json（gray_cpu_ens.py 等產生）合併進 preds_test_tta.json。
只在沒有其他程式正在寫 preds_test_tta.json 時執行（Qwen3.8 / VLM 評分程式結束時會整份寫回）。
用法：python merge_side.py side_hot_small4.json [side_xxx.json ...]
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    # 可用 target=<檔名> 合併到別的預測檔（例如副本），避免和正在寫 preds_test_tta.json 的程式衝突
    target = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("target=")), "preds_test_tta.json")
    path = os.path.join(HERE, target)
    d = json.load(open(path, encoding="utf-8"))
    for f in [a for a in sys.argv[1:] if not a.startswith("target=")]:
        side = json.load(open(os.path.join(HERE, f), encoding="utf-8"))
        for k, j, v in side["values"]:
            d[k][j][side["field"]] = v
        print("merged %s（%d 片）" % (side["field"], len(side["values"])))
    json.dump(d, open(path, "w", encoding="utf-8"), ensure_ascii=False)
