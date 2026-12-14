# -*- coding: utf-8 -*-
"""灰階 IR 的 hotspot 只保留「同編號 EO 圖有 crack」的，其餘改回 solar_panel。

依據：D 實驗（只在灰階 IR 預測 hotspot）hotspot 只有 0.031 → 灰階 hotspot 大多是誤報；
但完全拿掉灰階 hotspot（E、F）文字分數會變 0 → 有成因類別只在灰階圖配對到。
訓練集裡 EO 有 crack 時 IR 有 hotspot 的比例 83%（破裂造成發熱），這類 hotspot 很可能是真的，
也正是「破裂型」成因類別；沒有 EO crack 佐證的灰階 hotspot 則多半是誤報。
用法：python gray_filter.py <輸入提交檔> <輸出提交檔>
"""
import json, os, sys, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(src, out):
    s = json.load(open(os.path.join(ROOT, src), encoding="utf-8"))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    kept = moved = 0
    for k, v in s.items():
        if "/IR/" not in k or (d.get(k) and d[k][0].get("color")):
            continue
        eo_crack = any(o["label"] == "crack" for o in s.get(k.replace("/IR/", "/EO/"), []))
        for o in v:
            if o["label"] != "hotspot":
                continue
            if eo_crack:
                kept += 1
            else:
                o["label"] = "solar_panel"
                o.pop("reason", None)
                moved += 1
    json.dump(s, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
    print("灰階 hotspot：保留 %d 個（EO 有 crack），改回 solar_panel %d 個" % (kept, moved))
    env = dict(os.environ, PYTHONUTF8="1")
    subprocess.run([sys.executable, os.path.join(ROOT, "author-kit_1012", "make_submission.py"), "--check",
                    os.path.join(ROOT, out)], env=env)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
