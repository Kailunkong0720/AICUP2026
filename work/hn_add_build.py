# -*- coding: utf-8 -*-
"""12/1 晚 主線：困難負例方框 CNN（work/sq_cnn_hn.pt）→ 只加候選 PU40_HN9（排行榜約 1/9 真，之後只當 sup_color.py 的負例標籤）。
原本是主線在終端機的臨時程式，12/2 由 fork 依主線描述寫成檔案以便重現（輸出需和原 …_PU40_HN9.json 逐位元相同，E7B2FBC3…）。
  1. 推論：python sq_cnn.py infer weights=sq_cnn_hn.pt out=sq_cnn_hits_hn.json（[cx, cy, p]）
  2. 本程式：p ≥ pmin（0.999），**不做** sq_cnn_add.filtered 的後處理；sq_cnn_add.panels 指派面板；
     base 沒選、偵測信心 ≥ 0.65 的面板全部改標 hotspot（理由句 = base 彩色 hotspot 最常見那句，同 sq_cnn_add）
用法：python hn_add_build.py base=<提交檔> out=<輸出> [src=sq_cnn_hits_hn.json] [pmin=0.999]
"""
import collections, hashlib, json, os, sys
import color_base
import sq_cnn_add as A
from fs_eval import color_hot

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def main(base, out, src="sq_cnn_hits_hn.json", pmin=0.999):
    d, keys, sel, by = color_base.load()
    H = json.load(open(os.path.join(HERE, src)))
    P = A.panels({k: [h for h in hs if h[2] >= pmin] for k, hs in H.items()}, sel, by)
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cur, kj2obj = color_hot(S, d, sel, by)
    L = sorted(x for x in P if x not in cur and x in kj2obj and d[x[0]][x[1]]["conf"] >= 0.65)
    reason = collections.Counter(S[kk][i].get("reason") for x in cur for kk, i in [kj2obj[x]]).most_common(1)[0][0]
    for x in L:
        kk, i = kj2obj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("HN 方框面板 %d（已選 %d）；新增 %d → %s（SHA-256 %s）" % (len(P), len([x for x in P if x in cur]), len(L), out,
          hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["out"], o.get("src", "sq_cnn_hits_hn.json"), float(o.get("pmin", 0.999)))
