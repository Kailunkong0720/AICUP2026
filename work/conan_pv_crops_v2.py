# -*- coding: utf-8 -*-
"""conan-gpu 11/28：pvpanel v2 的多色盤 PV-HSD 面板切圖（arXiv 2512.06504 多色盤一致性的想法）。
PV-HSD 的 JPG 內含 DJI R-JPEG 輻射原始檔（APP3，640×512 uint16，T = raw / 64 − 273.15）。
每張圖用同一組面板（conan_panels.json，順序同 conan_pv_crops.py）再做兩個視角：
  pal  ：T 依面板內像素 1%–99.8% 百分位線性拉伸（模擬相機自動色階）→ 我們測試圖的色盤（palette.npy，BGR）→ ir_color.normalize_ir → 灰階
  white：同一拉伸的白熱灰階（不是偽彩色，normalize_ir 原樣通過）
第三個視角 = 原本的 ironbow 預覽（conan_pv_crops.npz 的 X）。
輸出 D:\\AICUP_ext\\PV-HSD-2025\\conan_pv_crops_v2.npz：Xpal、Xwhite（float16，N×3×96×64，列順序 = conan_pv_crops.npz）
用法：python conan_pv_crops_v2.py [check=1（只檢查溫度圖和預覽是否對齊）]
"""
import json, os, struct, sys, time
import numpy as np
import cv2
import hotspot_cls as H
from ir_color import normalize_ir

PV = __import__("ext_path").dev(r"D:\AICUP_ext\PV-HSD-2025")
PAL = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "palette.npy"))


def temperature(b, h=512, w=640):
    i, raw = 2, b""
    while i < len(b) - 4 and b[i] == 0xFF and b[i + 1] != 0xDA:
        L = struct.unpack(">H", b[i + 2:i + 4])[0]
        if b[i + 1] == 0xE3:
            raw += b[i + 4:i + 2 + L]
        i += 2 + L
    if len(raw) < h * w * 2:
        return None
    return np.frombuffer(raw[:h * w * 2], "<u2").reshape(h, w).astype(np.float32) / 64.0 - 273.15


def views(T, polys=None):
    """拉伸範圍用「面板內像素」的 1%–99.8% 百分位（測試圖 / 相機預覽的色階是以面板為主；用整張圖會被熱地面壓暗）。"""
    v = T
    if polys:
        m = np.zeros(T.shape, np.uint8)
        for p in polys:
            cv2.fillPoly(m, [np.round(np.asarray(p)).astype(np.int32)], 1)
        if m.sum() > 500:
            v = T[m > 0]
    lo, hi = np.percentile(v, [1, 99.8])
    idx = np.clip((T - lo) / max(hi - lo, 1e-3) * 255, 0, 255).astype(np.uint8)
    pal = normalize_ir(PAL[idx])                                       # 測試色盤 → 和測試圖同一條反推
    white = cv2.cvtColor(idx, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(pal, cv2.COLOR_BGR2GRAY), cv2.cvtColor(white, cv2.COLOR_BGR2GRAY)


def main(check):
    H.set_crop(64, 96); H.set_margin(0)
    d = json.load(open(os.path.join(PV, "conan_panels.json")))
    items = [(k, v) for k, v in sorted(d.items()) if v["panels"]]
    if check:
        for k, v in items[:5]:
            b = open(os.path.join(PV, k), "rb").read(); T = temperature(b)
            im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR); g = cv2.cvtColor(normalize_ir(im), cv2.COLOR_BGR2GRAY)
            print("%s 溫度圖 vs 預覽灰階 相關 %.3f" % (k, np.corrcoef(T.ravel(), g.ravel().astype(np.float32))[0, 1]))
        return
    n = sum(len(v["panels"]) for _, v in items)
    Xp = np.zeros((n, 3, 96, 64), np.float16); Xw = np.zeros_like(Xp); i = 0; t0 = time.time(); miss = 0
    for m, (k, v) in enumerate(items):
        b = open(os.path.join(PV, k), "rb").read(); T = temperature(b)
        if T is None:                                                   # 沒有輻射資料：退回預覽灰階
            miss += 1
            im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR); gp = gw = cv2.cvtColor(normalize_ir(im), cv2.COLOR_BGR2GRAY)
        else:
            gp, gw = views(T, [q["points"] for q in v["panels"]])
        polys = [q["points"] for q in v["panels"]]
        mp, sp = H.image_stats(gp, polys); mw, sw = H.image_stats(gw, polys)
        for q in v["panels"]:
            Xp[i] = H.make_input(gp, q["points"], mp, sp); Xw[i] = H.make_input(gw, q["points"], mw, sw); i += 1
        if (m + 1) % 1000 == 0:
            print("%d 張（%.0f s）" % (m + 1, time.time() - t0), flush=True)
    out = os.path.join(PV, "conan_pv_crops_v2.npz")
    np.savez(out, Xpal=Xp[:i], Xwhite=Xw[:i])
    print("→ %s：%d 片、沒有輻射資料 %d 張、%.2f GB、%.0f s" % (out, i, miss, os.path.getsize(out) / 1e9, time.time() - t0), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("check") == "1")
