# -*- coding: utf-8 -*-
"""以 Codex 的前景裁切（D:\\codextaiyang\\src\\fg_refine.py，只讀）為基礎，疊加我們的 Private-only 改進（10/27）。

基礎 = Codex pairwise a0257/top17（0.8749573）。步驟：
  1. （可選 --gadq）灰階密集圖換成 gadq 的 hotspot 標籤（5 進 5 出、8 張圖；已證實 Public 不變、G02 校準支持）
  2. 依影像類型裁切外框 + 留邊：EO、灰階近拍、灰階密集（中位數面板短邊 < 40 px）、彩色 IR；負數 = 不動
排行榜（Codex）：EO 0.5 / 近拍 0.5 / 密集與彩色不動 = 0.8791521（目前 Public 最高）。
密集灰階只在 Private 評分 → 依 G02 驗證選留邊（不留 0.845、0.75 → 0.887、1.0 → 0.905）。
用法：python fg_build.py --eo 0.5 --ir-close 0.5 --ir-dense 1.0 --ir-color -1 --gadq
"""
import argparse, hashlib, json, math, os, sys
import numpy as np
import cv2
from shapely.geometry import Polygon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 專案根目錄（work 的上一層）；打包到別處也能用
# 可重現：優先使用專案內的備份（repro/），沒有才用 Codex 的 D 槽原檔（兩者 SHA-256 相同，見 repro/REPRODUCE.md）
_CODEX = os.path.join(ROOT, "repro", "codex_src")
sys.path.insert(0, _CODEX if os.path.isdir(_CODEX) else __import__("ext_path").ext("codex_src", r"D:\codextaiyang\src"))
from fg_refine import refine_image
from build_fg_refined_submission import imread, is_color, poly, short_side, fmt

_BASE_LOCAL = os.path.join(ROOT, "repro", "inputs", "submission_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json")
BASE = _BASE_LOCAL if os.path.exists(_BASE_LOCAL) else \
    __import__("ext_path").dev(r"D:\codextaiyang\results\submission_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eo", type=float, default=0.5)
    ap.add_argument("--ir-close", type=float, default=0.5)
    ap.add_argument("--ir-dense", type=float, default=1.0)
    ap.add_argument("--ir-color", type=float, default=-1)
    ap.add_argument("--dense-px", type=float, default=40)
    ap.add_argument("--gadq", action="store_true")
    ap.add_argument("--color-trim", action="store_true", help="彩色 IR 只裁不擴（裁切結果 ∩ 原外框）")
    a = ap.parse_args()
    tag = "eo%s_irc%s_ird%s_col%s%s" % (fmt(a.eo, 0), fmt(a.ir_close, 0), fmt(a.ir_dense, 0), fmt(a.ir_color, a.color_trim), "_gadq" if a.gadq else "")
    base = json.load(open(BASE, encoding="utf-8"))
    if a.gadq:
        E = json.load(open(os.path.join(ROOT, "submission_TC_consq_eoFixA.json"), encoding="utf-8"))
        G = json.load(open(os.path.join(ROOT, "submission_TC_gadq_eoFixA.json"), encoding="utf-8"))
        keys = [k for k in G if G[k] != E[k]]
        for k in keys:
            assert base[k] == E[k], "base 的灰階影像和 eoFixA 不同：%s" % k
            base[k] = G[k]
        print("gadq：換掉 %d 張灰階密集圖的標籤" % len(keys))
    out, stats = {}, {}
    for key, objs in base.items():
        mod = key.split("/")[1]
        img = imread(os.path.join(ROOT, "9_30_test_set", key.replace("/", os.sep)))
        if mod == "EO":
            kind, pad = "EO", a.eo
        elif is_color(img):
            kind, pad = "IR_color", a.ir_color
        elif short_side(objs) < a.dense_px:
            kind, pad = "IR_gray_dense", a.ir_dense
        else:
            kind, pad = "IR_gray_close", a.ir_close
        st = stats.setdefault(kind, {"images": 0, "n": 0, "dropped": 0, "kept_orig": 0, "pad": pad})
        st["images"] += 1
        if pad < 0:
            out[key] = objs; st["n"] += len(objs)
            continue
        ref = refine_image(img, [o["points"] for o in objs], None, thr=20, mode="clip", overlap="nearest", pad=pad,
                           trim_only=(kind == "IR_color" and a.color_trim))
        new = []
        for o, r in zip(objs, ref):
            st["n"] += 1
            if r is None or len(r) < 3 or poly(r).area <= 0:
                if o["label"] == "solar_panel":
                    st["dropped"] += 1
                    continue
                st["kept_orig"] += 1
                new.append(o)
                continue
            new.append(dict(o, points=r))
        out[key] = new
    # Codex pairwise 版換進的 hotspot 有 5 個沒有 reason（配對成功時單句分數記 0）→ 依我們的規則補上
    reasons = json.load(open(os.path.join(ROOT, "work", "reasons_TC.json"), encoding="utf-8"))
    fixed = []
    for key, v in out.items():
        for i, o in enumerate(v):
            if o["label"] == "hotspot" and not (o.get("reason") or "").strip():
                crack = any(x["label"] == "crack" for x in out.get(key.replace("/IR/", "/EO/"), []))
                v[i] = dict(o, reason=reasons["hotspot_eo_crack" if crack else "hotspot_eo_ok"])
                fixed.append(key.split("/")[-1])
    print("補上理由：%d 個 %s" % (len(fixed), fixed))
    labels = {}
    for key, v in out.items():
        assert len(v) <= 500
        for o in v:
            assert o["label"] in ("solar_panel", "hotspot", "crack") and 2 <= len(o["points"]) <= 100
            assert all(math.isfinite(c) for pt in o["points"] for c in pt) and poly(o["points"]).area > 0
            labels[o["label"]] = labels.get(o["label"], 0) + 1
    path = os.path.join(ROOT, "submission_TC_fg_%s.json" % tag)
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(os.path.basename(path), sum(len(v) for v in out.values()), labels, "sha256", hashlib.sha256(open(path, "rb").read()).hexdigest()[:16])
    for k, s in stats.items():
        print("  ", k, s)


if __name__ == "__main__":
    main()
