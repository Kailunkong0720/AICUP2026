# -*- coding: utf-8 -*-
"""彩色影像按類別混合兩個繳交檔（11/7）。hotspot 和 solar_panel 各自評分，可以各用排行榜上較好的外框；S4 的 solar 較高、S3 的 hotspot 較高就是這個情況。
兩個檔案的彩色物件順序、類別必須相同，否則中止；非彩色影像完全取自 hotspot 檔。
other=d.json：非彩色影像改取自這個檔（彩色模型是從舊基礎檔建的，EO 和灰階要用最新修補的版本）。
用法：python class_mix.py solar=a.json hotspot=b.json out=c.json [other=d.json]
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from build_fg_refined_submission import is_color, imread


def main(solar, hotspot, out, other=None):
    A = json.load(open(os.path.join(ROOT, solar), encoding="utf-8"))
    B = json.load(open(os.path.join(ROOT, hotspot), encoding="utf-8"))
    O = json.load(open(os.path.join(ROOT, other), encoding="utf-8")) if other else None
    if set(A) != set(B) or (O is not None and set(O) != set(B)):
        raise SystemExit("影像集合不同")
    n = {"solar_panel": 0, "hotspot": 0}
    for k in sorted(B):
        if "/IR/" not in k or not B[k] or not is_color(imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))):
            if O is not None:
                B[k] = O[k]
            elif A[k] != B[k]:
                raise SystemExit("非彩色影像不同：%s" % k)
            continue
        if len(A[k]) != len(B[k]):
            raise SystemExit("片數不同：%s" % k)
        new = []
        for a, b in zip(A[k], B[k]):
            if a["label"] != b["label"] or a.get("reason") != b.get("reason"):
                raise SystemExit("類別或理由不同：%s" % k)
            new.append(a if a["label"] == "solar_panel" else b)
            n[a["label"]] += 1
        B[k] = new
    path = os.path.join(ROOT, out)
    json.dump(B, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("彩色 solar 取自 %s（%d 片）、hotspot 取自 %s（%d 片）→ %s（SHA-256 %s）" % (solar, n["solar_panel"], hotspot, n["hotspot"], out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["solar"], o["hotspot"], o["out"], o.get("other"))
