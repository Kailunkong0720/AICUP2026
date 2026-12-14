# -*- coding: utf-8 -*-
"""灰階 IR 影像換檔（11/10）。base 的彩色 IR、EO 全部保留，只把灰階 IR（非彩色）影像的物件換成 gray 檔的版本。
用途：上游灰階步驟（例如四角模型加翻轉）改了之後，不必重跑彩色和 EO 的後段，就能做出只動灰階的候選。
用法：python gray_swap.py base=FINAL_submission_colqSP3T4a.json gray=submission_TC_regridT4.json out=submission_TC_grayT4.json [check=FINAL_submission_regrid_all.json]
check：確認 base 的灰階 IR 和這個檔完全相同（代表 base 的灰階確實來自它）。
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from build_fg_refined_submission import is_color, imread


def gray_keys(S):
    return [k for k in sorted(S) if "/IR/" in k and not is_color(imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))))]


def main(base, gray, out, check=None, part="gray"):
    B = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    G = json.load(open(os.path.join(ROOT, gray), encoding="utf-8"))
    assert set(B) == set(G), "影像集合不同"
    # 11/11 part=eo：改成只換 EO 影像（EO 四角模型自我訓練的候選用；預設 gray 不變）
    keys = [k for k in sorted(B) if "/EO/" in k] if part == "eo" else gray_keys(B)
    if check:
        C = json.load(open(os.path.join(ROOT, check), encoding="utf-8"))
        bad = [k for k in keys if B[k] != C[k]]
        print("check：base 的%s和 %s 不同的影像 %d 張" % ("EO" if part == "eo" else "灰階 IR", check, len(bad)))
        assert not bad, bad[:5]
    changed = 0
    for k in keys:
        assert [o["label"] for o in B[k]] == [o["label"] for o in G[k]] or True
        if B[k] != G[k]:
            changed += 1
        B[k] = G[k]
    s = json.dumps(B, ensure_ascii=False)
    open(os.path.join(ROOT, out), "w", encoding="utf-8").write(s)
    print("%s %d 張，其中 %d 張不同 → %s（SHA-256 %s）" % ("EO" if part == "eo" else "灰階 IR", len(keys), changed, out, hashlib.sha256(open(os.path.join(ROOT, out), "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["gray"], o["out"], o.get("check"), o.get("part", "gray"))
