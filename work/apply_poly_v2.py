# -*- coding: utf-8 -*-
"""把提交檔裡的多邊形換成新化簡方式（points_v2），類別、根因文字都不變。

依據 poly_exp.py（fold 0 官方 TIoU）：IR 用最小外接矩形放大 1.02 倍（0.855 → 0.8965），
EO 用凸包原樣（0.900 → 0.924）。
對應方式：同一張圖、舊多邊形座標完全相同 -> 換成同一個偵測的 points_v2（infer.py 同時輸出兩種）。
用法：python apply_poly_v2.py <有 points_v2 的原始預測檔> <輸入提交檔> <輸出提交檔>
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(raw_path, src, out, skip=("crack",)):
    """skip：這些類別保留舊多邊形。排行榜：crack 用新方式反而從 0.970 掉到 0.957
    （fold 0 的 EO 驗證只有面板、沒有 crack），所以 crack 預設維持舊的化簡方式。"""
    raw = json.load(open(os.path.join(HERE, raw_path), encoding="utf-8"))
    table = {}
    for k, objs in raw.items():
        for o in objs:
            table[(k, json.dumps(o["points"]))] = o["points_v2"]
    sub = json.load(open(os.path.join(ROOT, src), encoding="utf-8"))
    hit = miss = 0
    for k, objs in sub.items():
        for o in objs:
            if o["label"] in skip:
                continue
            new = table.get((k, json.dumps(o["points"])))
            if new:
                o["points"] = new
                hit += 1
            else:
                miss += 1
    json.dump(sub, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
    print("替換 %d 個多邊形，找不到對應 %d 個" % (hit, miss))
    env = dict(os.environ, PYTHONUTF8="1")
    subprocess.run([sys.executable, os.path.join(ROOT, "author-kit_1012", "make_submission.py"), "--check",
                    os.path.join(ROOT, out)], env=env)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
