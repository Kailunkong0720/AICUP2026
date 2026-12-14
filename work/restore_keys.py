# -*- coding: utf-8 -*-
"""把指定影像的物件從另一個檔案還原回來（11/17；取代 11/13 手動還原 test_034 的步驟，讓 closefix2 版可重現）。
closefix2 在 IRsp3 上改了 17 張，其中 test_034 不在原本 18 張 Private 名單內，而且刪掉的是底排被截斷面板的主框、
只留下楔形碎片（看起來是改錯）→ 還原成最終檔的版本，剩 16 張。
用法：python restore_keys.py base=submission_TC_IRsp3_cf2raw.json src=FINAL_submission_IRsp3.json keys=test_034 out=submission_TC_IRsp3_cf2.json
keys：以逗號分隔的影像檔名（不含副檔名）；mod 預設 IR。
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(base, src, keys, out, mod="IR"):
    B = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    S = json.load(open(os.path.join(ROOT, src), encoding="utf-8"))
    names = set(keys.split(","))
    hit = [k for k in B if "/%s/" % mod in k and os.path.splitext(k.split("/")[-1])[0] in names]
    assert len(hit) == len(names), (hit, names)
    for k in hit:
        B[k] = S[k]
    path = os.path.join(ROOT, out)
    json.dump(B, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("還原 %s → %s（SHA-256 %s）" % (hit, out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["src"], o["keys"], o["out"], o.get("mod", "IR"))
