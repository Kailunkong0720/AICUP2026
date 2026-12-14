# -*- coding: utf-8 -*-
"""彩色 hotspot「只加不換」（11/26；HDTA20 排行榜 0.8916854 新最高）。
用 pdg3_build 的保護公式算出換片清單，只取換進的前 k 片改標 hotspot，換出的全部保留 → 彩色 hotspot 900 → 900 + k。
依據：新增一片只要真的機率 > F1 / (2 × 平均 TIoU) ≈ 0.35 就加分；HDTA20 反推前 20 片約 39%。
用法：python add_only.py field=dt_dt_peak_scores.json k=20 base=<提交檔> out=<輸出> [mode=avg]
"""
import hashlib, io, json, os, sys, contextlib
import pdg3_build as P

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def main(field, k, base, out, mode="avg"):
    tmp = "work/_addonly_tmp.json"
    with contextlib.redirect_stdout(io.StringIO()):
        P.main(field, mode, tmp, base=base, k=k)
    B = json.load(open(os.path.join(ROOT, base), encoding="utf-8")); X = json.load(open(os.path.join(ROOT, tmp), encoding="utf-8"))
    n_in = n_back = 0
    for key in B:
        for i, (a, b) in enumerate(zip(B[key], X[key])):
            if a["label"] == "hotspot" and b["label"] != "hotspot":
                X[key][i] = a; n_back += 1
            elif a["label"] != "hotspot" and b["label"] == "hotspot":
                n_in += 1
    os.remove(os.path.join(ROOT, tmp))
    json.dump(X, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False)
    print("新增 %d、保留原選片 %d → %s（SHA-256 %s）" % (n_in, n_back, out, hashlib.sha256(open(os.path.join(ROOT, out), "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["field"], int(o["k"]), o["base"], o["out"], o.get("mode", "avg"))
