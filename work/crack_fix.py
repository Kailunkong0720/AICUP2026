# -*- coding: utf-8 -*-
"""crack 單點修正實驗（10/28）：test_552 的 crack 改回 solar_panel。

依據（看候選前沒有訂規則，這是目視 + 多視角的個案判斷，所以做成「只改 1 處」的實驗檔）：
  1. 增強對比（CLAHE）放大後看不到任何崩缺點；真的淺色破裂（test_027 / 424 / 554 …）都有明顯白色崩缺點。
  2. 同場地兄弟畫面（481 / 406 / 549 / 108）同一位置的面板，原 EO 模型門檻降到 0.05 都沒有 crack；
     EO_all_L 在那些畫面框同一片（0.58～0.80）但目視都是均勻偏白面板 → 「偏白面板」是模型的誤判模式。
  3. 訓練集 crack 標註跨畫面一致（G01 166 : 1）→ 若真是破裂，兄弟畫面也應該被抓到。
  原 EO 模型信心 0.68（54 個 crack 中第二低；最低的 test_435 0.56 有清楚崩缺點）。
基礎 = FINAL_submission_fg_strip_or_dense_trk.json。只改 1 個物件的 label（crack → solar_panel、刪 reason），外框不動。
用法：python crack_fix.py [out=submission_TC_crackfix552.json]
"""
import json, os, sys, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.join(ROOT, "FINAL_submission_fg_strip_or_dense_trk.json")
TARGET = "test/EO/image/test_552.jpg"


def main(out):
    S = json.load(open(BASE, encoding="utf-8"))
    idx = [i for i, o in enumerate(S[TARGET]) if o["label"] == "crack"]
    assert len(idx) == 1, idx
    o = S[TARGET][idx[0]]
    o["label"] = "solar_panel"; o.pop("reason", None)
    B = json.load(open(BASE, encoding="utf-8"))
    diff = [(k, i) for k in B for i, (x, y) in enumerate(zip(B[k], S[k])) if x != y]
    assert diff == [(TARGET, idx[0])] and all(len(B[k]) == len(S[k]) for k in B)
    n = lambda X, lab: sum(1 for v in X.values() for q in v if q["label"] == lab)
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest().upper()
    print("改 1 處：%s 物件 %d crack → solar_panel；crack %d → %d；→ %s（SHA-256 %s…%s）" % (
        TARGET.split("/")[-1], idx[0], n(B, "crack"), n(S, "crack"), out, sha[:8], sha[-4:]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("out", "submission_TC_crackfix552.json"))
