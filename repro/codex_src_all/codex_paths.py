# -*- coding: utf-8 -*-
"""Codex 程式的兩個根目錄（12/10 加入，讓程式能在別台電腦執行；開發機上的行為不變）。
AICUP：環境變數 AICUP_ROOT，否則 = 本檔往上兩層（套件根目錄）。
CODEX：環境變數 CODEX_ROOT，否則 <套件>/codex_workdir（存在時），否則開發機的 D:\\codextaiyang。"""
import os

_UP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AICUP = os.environ.get("AICUP_ROOT") or _UP
_W = os.path.join(AICUP, "codex_workdir")
CODEX = os.environ.get("CODEX_ROOT") or (_W if os.path.isdir(_W) else "D:\\codextaiyang")
