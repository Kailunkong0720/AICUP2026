# -*- coding: utf-8 -*-
"""Open-file logger for every Python process of the reproduction chain (12/09 fork).

Put this folder on PYTHONPATH and set REPRO_OPENLOG=<log file>; every Python process (including subprocesses that
scripts such as auto_chain.py start) then appends one line per distinct file it opens:
    R|W <tab> pid <tab> script <tab> absolute path
plus, at exit, "M" lines for imported modules and an "S" line for the main script.
Files inside the Python install / venv and the Windows folder are skipped. Nothing else changes.
REPRO_FORCE_CPU=1 additionally hides the GPU (CUDA_VISIBLE_DEVICES=-1) before torch is imported (other-machine simulation).
Used by repro/verify_package.ps1 -Audit (files opened outside the package) and repro/make_package.py (A-layer list).
"""
import os
import sys

if os.environ.get("REPRO_FORCE_CPU"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

_LOG = os.environ.get("REPRO_OPENLOG")
if _LOG:
    _busy = [False]
    _seen = set()
    _skip = [os.path.normcase(os.path.abspath(p)) + os.sep for p in (sys.prefix, sys.base_prefix, os.environ.get("SystemRoot", "C:\\Windows"))]
    _WFLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

    def _script():
        return os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else "?"

    def _write(lines):
        _busy[0] = True
        try:
            with open(_LOG, "a", encoding="utf-8") as f:
                f.write("".join(lines))
        except Exception:
            pass
        finally:
            _busy[0] = False

    def _hook(event, args):
        if event != "open" or _busy[0] or not args:
            return
        p = args[0]
        if p is None or isinstance(p, int):
            return
        try:
            if isinstance(p, bytes):
                p = os.fsdecode(p)
            a = os.path.normcase(os.path.abspath(os.fspath(p)))
        except Exception:
            return
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        w = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(flags, int) and bool(flags & _WFLAGS))
        key = (a, w)
        if key in _seen or any(a.startswith(s) for s in _skip):
            return
        _seen.add(key)
        _write(["%s\t%d\t%s\t%s\n" % ("W" if w else "R", os.getpid(), _script(), a)])

    def _at_exit():
        out = []
        if sys.argv and sys.argv[0]:
            out.append("S\t%d\t%s\t%s\n" % (os.getpid(), _script(), os.path.normcase(os.path.abspath(sys.argv[0]))))
        for m in list(sys.modules.values()):
            f = getattr(m, "__file__", None)
            if not f:
                continue
            a = os.path.normcase(os.path.abspath(f))
            if not any(a.startswith(s) for s in _skip):
                out.append("M\t%d\t%s\t%s\n" % (os.getpid(), _script(), a))
        if out:
            _write(out)

    import atexit
    atexit.register(_at_exit)
    sys.addaudithook(_hook)
