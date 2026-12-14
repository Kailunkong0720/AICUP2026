# -*- coding: utf-8 -*-
"""彩色外框混合（11/7）：a + α(b − a)，逐角點。兩類分開評分，所以 solar、hotspot 可用不同 α，一次上傳量到兩條曲線的各一點。
想法：b 單獨比 a 差，但兩者誤差不完全相同時，平均仍可能比兩者都好。兩個檔的全域尺寸和位置要先對齊，分數才只反映每片的差異。
非彩色影像完全取自 a。角點順序不一致的片（平均角點距離 > 4 px）保留 a 並計數。
用法：python color_blend.py a=A.json b=B.json out=C.json solar=0.5 hotspot=0.3
"""
import hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from build_fg_refined_submission import is_color, imread


def main(a, b, out, sol, hot):
    A = json.load(open(os.path.join(ROOT, a), encoding="utf-8")); B = json.load(open(os.path.join(ROOT, b), encoding="utf-8"))
    if set(A) != set(B):
        raise SystemExit("影像集合不同")
    n = kept = 0; dist = []
    alpha = {"solar_panel": sol, "hotspot": hot}
    for k in sorted(A):
        if "/IR/" not in k or not A[k] or not is_color(imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))):
            continue
        if len(A[k]) != len(B[k]):
            raise SystemExit("片數不同：%s" % k)
        new = []
        for x, y in zip(A[k], B[k]):
            if x["label"] != y["label"] or x.get("reason") != y.get("reason"):
                raise SystemExit("類別或理由不同：%s" % k)
            p, q = np.asarray(x["points"], float), np.asarray(y["points"], float)
            if p.shape != q.shape or x["label"] not in alpha:
                new.append(x); kept += 1; continue
            d = float(np.linalg.norm(p - q, axis=1).mean()); dist.append(d)
            if d > 4:
                new.append(x); kept += 1; continue
            r = p + alpha[x["label"]] * (q - p)
            new.append(dict(x, points=[[round(float(u), 2), round(float(v), 2)] for u, v in r])); n += 1
        A[k] = new
    path = os.path.join(ROOT, out)
    json.dump(A, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("混合 %d 片、保留 %d 片；角點平均距離 中位 %.3f、95%% %.3f px；α solar %.2f hotspot %.2f → %s（SHA-256 %s）" % (n, kept, np.median(dist), np.percentile(dist, 95), sol, hot, out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["a"], o["b"], o["out"], float(o["solar"]), float(o["hotspot"]))
