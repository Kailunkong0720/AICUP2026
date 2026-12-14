# -*- coding: utf-8 -*-
"""碎片框來源掃描（11/26）：對很多「別的版本」輸出逐一套 eo_fragfix 規則（base = 現行最終檔），列出每個來源會改哪些影像。
只讀，不寫提交檔；結果寫 work/scan_fragfix.json：{來源: {影像: 換掉的 base 框數}}。
用法：python scan_fragfix.py base=FINAL_submission_AUTO_OBBT_EOP_FF26LI.json
"""
import glob, io, json, os, sys, contextlib
import eo_fragfix as E

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def main(base):
    K = json.load(open(os.path.join(HERE, "test_kinds.json")))
    B = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    srcs = sorted(set(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "*submission*.json"))) - {base})
    res = {}
    for s in srcs:
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                E.main(s, base, "work/_scan_tmp.json", kinds="EO,IRgray_close,IRgray_dense,IRcol_dense")
            X = json.load(open(os.path.join(HERE, "_scan_tmp.json"), encoding="utf-8"))
            ch = {k: len(B[k]) - len(X[k]) for k in B if X[k] != B[k]}
            if ch:
                res[s] = ch; print(s, ch, flush=True)
        except Exception as e:
            print(s, "略過", type(e).__name__, str(e)[:80], flush=True)
    os.remove(os.path.join(HERE, "_scan_tmp.json"))
    json.dump(res, open(os.path.join(HERE, "scan_fragfix.json"), "w"), indent=1)
    allk = sorted({k for v in res.values() for k in v})
    print("來源 %d 個有改動；不同影像 %d 張：%s" % (len(res), len(allk), [k.split("/")[-1] + "(" + K[k] + ")" for k in allk]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_AUTO_OBBT_EOP_FF26LI.json"))
