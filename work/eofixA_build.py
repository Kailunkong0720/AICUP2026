# -*- coding: utf-8 -*-
"""submission_TC_consq_eoFixA.json 的完整建檔流程（10/21 原本逐次在終端機執行 eo_fix.py，12/10 依紀錄整理成腳本）。全自動。
consq_best_eoL → 1920 + 3×3（黏連 / 切半 / 漏抓）→ 2240 + 3×3（黏連 / 漏抓）→ 2560 → 1600 → 2880（只修黏連），第 1 輪不開防護（= submission_TC_consq_eoFix.json），第 2–5 輪開影像類型防護（EO_FIX_GUARD=1）。
用法：python eofixA_build.py [src=submission_TC_consq_best_eoL.json] [out=submission_TC_consq_eoFixA.json]"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
o = dict(a.split("=", 1) for a in sys.argv[1:])
src, out = o.get("src", "submission_TC_consq_best_eoL.json"), o.get("out", "submission_TC_consq_eoFixA.json")
STEPS = [("t3v2_f1920", "merge,split,add"), ("t3v2_f2240", "merge,add"), ("f2560", "merge"), ("f1600", "merge"), ("f2880", "merge")]
cur = src
for i, (nm, only) in enumerate(STEPS):
    dst = out if i == len(STEPS) - 1 else out.replace(".json", "_tmp%d.json" % i)
    subprocess.run([sys.executable, "eo_fix.py", cur, dst, "new=hulls65_test_EO_all_L_%s.json" % nm, "only=" + only], cwd=HERE, check=True,
                   env=dict(os.environ, EO_FIX_GUARD="1" if i else "0", PYTHONUTF8="1"))
    if i:
        os.remove(os.path.join(ROOT, cur)); os.remove(os.path.join(HERE, cur.replace(".json", "_changes.json")))
    cur = dst
