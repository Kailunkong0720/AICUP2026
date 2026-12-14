# -*- coding: utf-8 -*-
"""專案外輸入檔的位置（12/10）：先找 <專案根目錄>/repro/inputs/external/<相對路徑>（跨機器套件放這裡），
沒有才用原本開發機上的絕對路徑。兩邊是同一份檔案，只是位置不同，結果不變。"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "repro", "inputs", "external")


def ext(rel, dev_path):
    if rel == "codex_src":                 # Codex 程式副本（開發機 D:\\codextaiyang\\src 的備份）
        p = os.path.join(ROOT, "repro", "codex_src_all")
    else:
        p = os.path.join(DIR, *rel.split("/"))
    return p if os.path.exists(p) else dev_path


# 訓練 / 下載程式用到的四個資料夾：套件內有就用套件內的，否則用開發機原路徑；兩邊都沒有時回傳套件內的位置（請依 README 下載到那裡）。
_ROOTS = {"D:\\AICUP_ext": os.path.join(ROOT, "external_data", "AICUP_ext"), "D:\\codextaiyang": os.path.join(ROOT, "codex_workdir"),
          "D:\\太陽面板extradata": os.path.join(ROOT, "external_data", "extradata"), "D:\\AICUP_models": os.path.join(ROOT, "external_data", "models")}


def dev(path):
    p = path.replace("/", "\\")
    for a, b in _ROOTS.items():
        if p == a or p.startswith(a + "\\"):
            rest = [x for x in p[len(a):].split("\\") if x]
            return os.path.join(b, *rest) if os.path.isdir(b) or not os.path.isdir(a) else path
    return path
