# -*- coding: utf-8 -*-
"""一鍵產生候選檔（彩色選擇 + 灰階規則 + 組提交檔 + poly2 外框 + EO 面板 YOLO11l）。

  python build_variant.py <名稱> [color=hot_cc,an_knn,vlm_avg,vlm8_avg,vlmI_avg3] [w=1.5,1.5,1,1,1] [n=900]
                                  [gray=g20r|policy] [gfield=hot_big8] [gn=122] [cap=1]
預設 = 目前主版本 submission_TC_consq_best_eoL.json（0.8698）。輸出 ../submission_TC_<名稱>_eoL.json，
並印出和主版本相差幾個 hotspot。
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BEST = "submission_TC_consq_best_eoL.json"     # 10/20 主版本 0.8698（共識分類器改用含 Qwen3.8 的老師）
DEFAULT = dict(color="hot_ccq,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3", w="1.5,1.5,0.5,0.5,0.5,1.5", n="900",
               gray="g20r", gfield="hot_gbest8", gn="122", cap="1", extra="20")


def run(*args):
    env = dict(os.environ, PYTHONUTF8="1")
    r = subprocess.run([sys.executable] + list(args), cwd=HERE, env=env, capture_output=True, text=True,
                       encoding="utf-8")
    out = (r.stdout + r.stderr).strip().splitlines()
    if r.returncode:
        print("\n".join(out[-15:]))
        raise SystemExit("失敗：" + " ".join(args))
    return out


def hotspots(path):
    s = json.load(open(path, encoding="utf-8"))
    return {(k, tuple(map(tuple, o["points"]))) for k, v in s.items() for o in v if o["label"] == "hotspot"}


def main(name, o):
    tag = "TC_%s" % name
    sel = "preds_test_sel%s.json" % tag
    print(run("select_color.py", o.get("src", "preds_test_tta.json"), sel, "fields=" + o["color"], "n=" + o["n"],
              "w=" + o["w"])[-1])
    print(run("gray_policy.py", sel, sel, "mode=" + o["gray"], "field=" + o["gfield"], "n=" + o["gn"],
              "cap=" + o["cap"], "extra=" + o["extra"])[-1])
    run("build_submission.py", "preds=" + sel, "hotspot=0.8", "hotspot_color=0.5", "reasons=reasons_TC.json",
        "out=submission_%s.json" % tag)
    run("apply_poly_v2.py", "preds_test_v2b.json", "submission_%s.json" % tag, "submission_%s_poly2.json" % tag)
    run("geo_eo.py", "set", "submission_%s_poly2.json" % tag, "submission_%s_eoL.json" % tag, "run=EO_all_L")
    for f in ("submission_%s.json" % tag, "submission_%s_poly2.json" % tag):
        os.remove(os.path.join(ROOT, f))
    out = os.path.join(ROOT, "submission_%s_eoL.json" % tag)
    a, b = hotspots(os.path.join(ROOT, BEST)), hotspots(out)
    msg = "-> %s：hotspot %d 個，和主版本差 %d 個（加 %d、減 %d）" % (os.path.basename(out), len(b), len(a ^ b) // 2,
                                                                  len(b - a), len(a - b))
    print(msg)
    with open(os.path.join(HERE, "night_candidates.log"), "a", encoding="utf-8") as f:
        f.write("%s | %s\n" % (msg, " ".join("%s=%s" % kv for kv in o.items())))


if __name__ == "__main__":
    opts = dict(DEFAULT, **dict(a.split("=", 1) for a in sys.argv[2:]))
    main(sys.argv[1], opts)
