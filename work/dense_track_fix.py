# -*- coding: utf-8 -*-
"""灰階密集圖（只在 Private）軌跡一致化，保守版（10/28）。

依據：灰階標註跨畫面一致（訓練 G02 / G04 / G03 連結 100% 一致）；G02 多視角平均（fold 模型）前 190 片對中 179 → 188。
規則（只處理證據一致的矛盾軌跡；軌跡由 dense_tracks.py 建立）：
  選中比例 ≥ 80% 且軌跡平均混合分數（2/3 hot_gbest8 + 1/3 hot_m30_4）≥ 0.5 → 補齊漏選的視角（理由沿用軌跡內最多的句子）
  選中比例 ≤ 20% 且平均 ≤ 0.15 → 拿掉選中的視角
  其他（例如 3 / 11、平均 0.18：目視右緣有一致小亮點，但分類器全低）→ 不動
基礎 = FINAL_submission_fg_strip_or_dense.json。Public 必定不變（密集圖只在 Private，已多次證實）。
用法：python dense_track_fix.py [out=submission_TC_fg_strip_or_dense_trk.json]
"""
import json, os, sys, hashlib, collections
import numpy as np
from dense_tracks import tracks, scores, FINAL

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(out):
    S = json.load(open(FINAL, encoding="utf-8"))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    T = tracks()
    sc = scores(S, d, {k for t in T for k, _ in t})
    mix = lambda x: 2 / 3 * sc.get(x, (0, 0, 0))[0] + 1 / 3 * sc.get(x, (0, 0, 0))[1]
    added, removed = [], []
    for t in T:
        lab = [S[k][i]["label"] for k, i in t]
        nh = lab.count("hotspot")
        if nh == 0 or nh == len(t):
            continue
        frac, mean = nh / len(t), float(np.mean([mix(x) for x in t]))
        if frac >= 0.8 and mean >= 0.5:
            reason = collections.Counter(S[k][i]["reason"] for k, i in t if S[k][i]["label"] == "hotspot").most_common(1)[0][0]
            for k, i in t:
                if S[k][i]["label"] == "solar_panel":
                    S[k][i]["label"] = "hotspot"; S[k][i]["reason"] = reason
                    added.append((k.split("/")[-1][:-4], i, round(mix((k, i)), 3), nh, len(t), round(mean, 3)))
        elif frac <= 0.2 and mean <= 0.15:
            for k, i in t:
                if S[k][i]["label"] == "hotspot":
                    S[k][i]["label"] = "solar_panel"; S[k][i].pop("reason", None)
                    removed.append((k.split("/")[-1][:-4], i, round(mix((k, i)), 3), nh, len(t), round(mean, 3)))
    B = json.load(open(FINAL, encoding="utf-8"))
    for k in B:
        assert len(B[k]) == len(S[k])
        for x, y in zip(B[k], S[k]):
            assert x["points"] == y["points"]
            if y["label"] in ("hotspot", "crack"):
                assert (y.get("reason") or "").strip()
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest().upper()
    print("補齊 %d：%s" % (len(added), added))
    print("拿掉 %d：%s" % (len(removed), removed))
    print("→ %s；SHA-256 %s…%s" % (out, sha[:8], sha[-4:]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("out", "submission_TC_fg_strip_or_dense_trk.json"))
