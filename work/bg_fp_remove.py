# -*- coding: utf-8 -*-
"""方法 F1：刪除框在「沒有面板的地方」的 solar_panel 誤報（11/19）。
box_anomaly_scan.py 的 bg = 框內暗背景（亮度 ≤ 12）占比；正確面板框幾乎是 0。bg ≥ 0.3 的 5 個全部目視確認是誤報：
  EO test_096 / 109 / 146 / 322（同一場地 4 張）：陣列裡缺一片面板的空位（看得到地上的植物），被當成面板框起來；
  EO test_443：三角形框蓋在樹叢上。
下一名 bg 0.26（灰階密集 test_253，半片落在黑區、判斷不確定）不刪。只刪 solar_panel（hotspot 不動）。
用法：python bg_fp_remove.py base=FINAL_submission_ABCDE_fix.json out=submission_F1_bgfp.json [thr=0.3]
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(base, out, thr):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    scan = json.load(open(os.path.join(HERE, "box_anomaly.json"), encoding="utf-8"))
    drop = {}
    for r in scan:
        js = [s["j"] for s in r["sus"] if s["bg"] >= thr and S[r["key"]][s["j"]]["label"] == "solar_panel"]
        if js:
            drop[r["key"]] = set(js)
    for k, js in drop.items():
        S[k] = [o for i, o in enumerate(S[k]) if i not in js]
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print({k.split("/")[-1]: sorted(v) for k, v in drop.items()},
          "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_ABCDE_fix.json"), o["out"], float(o.get("thr", 0.3)))
