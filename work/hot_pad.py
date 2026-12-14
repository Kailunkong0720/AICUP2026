# -*- coding: utf-8 -*-
"""彩色 IR hotspot 專屬外框留邊實驗（10/29）。

目前彩色 IR 外框 = Codex fg_refine「只裁不擴」留邊 0.5（裁切結果 ∩ 原外框），hotspot 和 solar_panel 一起調（LB：原外框 → 0.5t
hotspot +0.0021）。這裡只重算 900 個彩色 hotspot 的外框（solar_panel 不動），測 hotspot 專屬的留邊。
彩色圖的物件在 fg_build 之後都沒被改過 → 和 Codex 基礎檔一一對應；用基礎檔外框重新 refine（整張圖一起，鄰片分界同原本）。
自我檢查：pad=0.5 時必須和最終檔的彩色 hotspot 外框完全相同。
用法：python hot_pad.py pad=0.25 [out=submission_TC_hotpad025.json]
"""
import json, os, sys, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from fg_refine import refine_image
from build_fg_refined_submission import imread, is_color, poly

BASE = os.path.join(ROOT, "repro", "inputs", "submission_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json")
FINAL = os.path.join(ROOT, "FINAL_submission_irgrid.json")


def build(pad):
    base = json.load(open(BASE, encoding="utf-8"))
    S = json.load(open(FINAL, encoding="utf-8"))
    n = same = 0; ious, ratios = [], []
    for key in sorted(S):
        if "/IR/" not in key:
            continue
        img = imread(os.path.join(ROOT, "9_30_test_set", key.replace("/", os.sep)))
        if not is_color(img):
            continue
        objs, fin = base[key], S[key]
        assert len(objs) == len(fin) and all(a["label"] == b["label"] for a, b in zip(objs, fin)), key
        if not any(o["label"] == "hotspot" for o in fin):
            continue
        ref = refine_image(img, [o["points"] for o in objs], None, thr=20, mode="clip", overlap="nearest", pad=pad, trim_only=True)
        for i, (o, r) in enumerate(zip(fin, ref)):
            if o["label"] != "hotspot" or r is None or len(r) < 3 or poly(r).area <= 0:
                continue
            n += 1
            if r == o["points"]:
                same += 1
            a, b = poly(o["points"]), poly(r)
            ious.append(a.intersection(b).area / a.union(b).area); ratios.append(b.area / a.area)
            fin[i] = dict(o, points=r)
    return S, n, same, np.array(ious), np.array(ratios)


def main(pad, out):
    S, n, same, ious, ratios = build(pad)
    print("pad %.2f：彩色 hotspot %d 個，和最終檔外框完全相同 %d 個；IoU 中位數 %.4f、最低 %.3f；面積比中位數 %.4f（5%%～95%%：%.3f～%.3f）" % (
        pad, n, same, np.median(ious), ious.min(), np.median(ratios), np.percentile(ratios, 5), np.percentile(ratios, 95)))
    if abs(pad - 0.5) < 1e-9:
        assert same == n, "自我檢查失敗：pad 0.5 應與最終檔完全相同"
        print("自我檢查通過：pad 0.5 重算 = 最終檔")
        return
    for k, v in S.items():
        for o in v:
            assert o["label"] in ("solar_panel", "hotspot", "crack") and 2 <= len(o["points"]) <= 100 and poly(o["points"]).area > 0
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()[:16]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    p = float(o.get("pad", 0.25))
    main(p, o.get("out", "submission_TC_hotpad%03d.json" % round(p * 100)))
