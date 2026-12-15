# -*- coding: utf-8 -*-
"""照常執行一支程式，同時記錄它讀寫了哪些檔案（11/5）。用來抓「只有這台電腦才有」的隱藏的相依檔案：
任何在打包資料夾、Python 環境、系統暫存以外被成功開啟的檔案，都會寫到 AUDIT_OUT（預設 work/audit_open.txt），之後由 verify_package.ps1 彙總。
用法：python ../repro/run_audited.py fg_build.py --eo 0.5 ...
"""
import atexit, os, runpy, sys

PKG = os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAFE = [PKG, os.path.normcase(sys.prefix), os.path.normcase(sys.base_prefix), os.path.normcase(os.environ.get("TEMP", "\0")), os.path.normcase(os.environ.get("SystemRoot", "\0"))]
OUT = os.environ.get("AUDIT_OUT", os.path.join(PKG, "work", "audit_open.txt"))
seen = set()


def hook(event, args):
    if event != "open" or not args:
        return
    p = args[0]
    if isinstance(p, bytes):
        p = p.decode(errors="ignore")
    if not isinstance(p, (str, os.PathLike)):
        return
    try:
        a = os.path.normcase(os.path.abspath(os.fspath(p)))
    except Exception:
        return
    if not any(a.startswith(s) for s in SAFE) and os.path.exists(a):
        seen.add(a)


def dump():
    if seen:
        with open(OUT, "a", encoding="utf-8") as f:
            for a in sorted(seen):
                f.write("%s\t%s\n" % (os.path.basename(sys.argv[0]), a))


sys.addaudithook(hook)
atexit.register(dump)
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
runpy.run_path(sys.argv[0], run_name="__main__")
