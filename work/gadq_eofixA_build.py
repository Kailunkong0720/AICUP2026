# -*- coding: utf-8 -*-
"""submission_TC_gadq_eoFixA.json 的完整建檔流程（10/22 原本在終端機執行，12/10 整理成腳本；EO 換法同 pdg_build.py）。全自動。
gray_adapt_build.py T=60（寫入 hot_gadq）→ build_variant.py gadq gfield=hot_gadq → EO 影像換成 submission_TC_consq_eoFixA.json 的 EO。
用法：python gadq_eofixA_build.py"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
env = dict(os.environ, PYTHONUTF8="1")
subprocess.run([sys.executable, "gray_adapt_build.py", "T=60"], cwd=HERE, env=env, check=True)
subprocess.run([sys.executable, "build_variant.py", "gadq", "gfield=hot_gadq"], cwd=HERE, env=env, check=True)
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
A, G = L("submission_TC_consq_eoFixA.json"), L("submission_TC_gadq_eoL.json")
out = {k: (A[k] if "/EO/" in k else G[k]) for k in A}
json.dump(out, open(os.path.join(ROOT, "submission_TC_gadq_eoFixA.json"), "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
os.remove(os.path.join(ROOT, "submission_TC_gadq_eoL.json"))
