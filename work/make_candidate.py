# -*- coding: utf-8 -*-
"""一鍵產生候選提交檔：彩色 hotspot 選擇 → 組提交檔 → 新多邊形（poly2）→ 1024 外框（geo）。
和主版本 submission_TC_ivlB_900_geo.json 只差彩色 hotspot 的判斷方式（灰階、文字、外框做法都相同）。
用法：python make_candidate.py <名稱> fields=hot_cnx,vlm_avg,... w=3,1,... [n=900]
  -> ../submission_TC_<名稱>_geo.json（中間檔：preds_test_selTC_<名稱>.json、submission_TC_<名稱>(_poly2).json）
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable


def run(*args):
    env = dict(os.environ, PYTHONUTF8="1")
    r = subprocess.run([PY] + list(args), cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8")
    out = (r.stdout + r.stderr).strip().splitlines()
    print("  " + (out[-1] if out else "(no output)"), flush=True)
    if r.returncode:
        print("\n".join(out[-20:]))
        sys.exit(1)


def main(name, fields, w, n, geo=False, gray=None):
    tag = "TC_%s" % name
    print(tag)
    run("select_color.py", "preds_test_tta.json", "preds_test_sel%s.json" % tag, "fields=" + fields, "n=%d" % n, "w=" + w)
    if gray:
        # 灰階 hotspot 重選（數量不變、保留 EO 有 crack 的 36 個，避免文字類別消失）
        run("gray_select.py", "preds_test_sel%s.json" % tag, "preds_test_sel%s.json" % tag, "keep_eo=1",
            "fields=" + gray, "w=" + ",".join(["1"] * len(gray.split(","))))
    run("build_submission.py", "preds=preds_test_sel%s.json" % tag, "hotspot=0.8", "hotspot_color=0.5",
        "reasons=reasons_TC.json", "out=submission_%s.json" % tag)
    run("apply_poly_v2.py", "preds_test_v2b.json", "submission_%s.json" % tag, "submission_%s_poly2.json" % tag)
    # 10/19 排行榜：1024 外框（geo）讓 hotspot -0.01、solar_panel -0.0015 → 預設不用，最終檔是 _poly2
    if geo:
        run("geo_apply.py", "submission_%s_poly2.json" % tag, "submission_%s_geo.json" % tag)
    print("-> submission_%s_%s.json" % (tag, "geo" if geo else "poly2"))


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1], opts["fields"], opts["w"], int(opts.get("n", 900)), opts.get("geo") == "1", opts.get("gray"))
