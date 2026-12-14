# -*- coding: utf-8 -*-
"""測試圖中「有前景、卻沒有任何外框覆蓋」的區塊（10/27）。
背景已被主辦單位塗黑 → 前景 ≈ 所有標註面板的聯集；沒被覆蓋的大塊前景可能是漏抓的面板。
對目前最終檔（submission_TC_fg_eo0.5_irc0.5_ird1_col0.5t_gadq.json）每張圖：
  前景（max channel > 20，開運算去雜點）− 外框聯集（外擴 2 px）→ 連通區塊，面積 ≥ 0.5 × 同圖面板中位數 → 候選
依影像類型統計數量、面積比、形狀（最小外接矩形長寬比 vs 同圖面板）。輸出 fg_missed.json 與幾張示意圖。
用法：python fg_missed.py
"""
import json, os, sys
import numpy as np
import cv2
sys.path.insert(0, __import__("ext_path").ext("codex_src", r"D:\codextaiyang\src"))
from fg_refine import foreground
from build_fg_refined_submission import imread, is_color, short_side

import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
SUB = os.path.join(ROOT, "submission_TC_fg_eo0.5_irc0.5_ird1_col0.5t_gadq.json")


def aspect(c):
    (w, h) = cv2.minAreaRect(c)[1]
    return max(w, h) / max(min(w, h), 1e-3)


def main():
    S = json.load(open(SUB, encoding="utf-8"))
    res, ex = {}, []
    for key, objs in S.items():
        mod = key.split("/")[1]
        img = imread(os.path.join(ROOT, "9_30_test_set", key.replace("/", os.sep)))
        kind = "EO" if mod == "EO" else ("IR_color" if is_color(img) else ("IR_dense" if short_side(objs) < 40 else "IR_close"))
        h, w = img.shape[:2]
        fg = foreground(img, 20)
        cov = np.zeros((h, w), np.uint8)
        areas, asp = [], []
        for o in objs:
            p = np.asarray(o["points"], np.float32)
            if len(p) < 3:
                continue
            cv2.fillPoly(cov, [np.round(p * 4).astype(np.int32)], 1, shift=2)
            areas.append(cv2.contourArea(p)); asp.append(aspect(p))
        if not areas:
            continue
        med, med_asp = float(np.median(areas)), float(np.median(asp))
        free = fg & ~cv2.dilate(cov, np.ones((5, 5), np.uint8)).astype(bool)
        n, lab, st, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), 8)
        r = res.setdefault(kind, {"images": 0, "fg_px": 0, "free_px": 0, "cand": 0, "cand_area_rel": [], "cand_aspect_rel": []})
        r["images"] += 1; r["fg_px"] += int(fg.sum()); r["free_px"] += int(free.sum())
        for i in range(1, n):
            a = st[i, cv2.CC_STAT_AREA]
            if a >= 0.5 * med:
                cnts, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                c = max(cnts, key=cv2.contourArea)
                r["cand"] += 1; r["cand_area_rel"].append(a / med); r["cand_aspect_rel"].append(aspect(c.astype(np.float32)) / med_asp)
                ex.append((kind, key, int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3]), round(a / med, 2)))
    for k, r in res.items():
        ar = np.array(r["cand_area_rel"]) if r["cand_area_rel"] else np.zeros(1)
        asr = np.array(r["cand_aspect_rel"]) if r["cand_aspect_rel"] else np.zeros(1)
        print("%-9s 圖 %4d｜未覆蓋前景 %.2f%%｜面板大小以上的未覆蓋區塊 %d 個（面積 / 中位數：中位 %.2f、90%% %.2f；長寬比 / 中位：中位 %.2f）" % (
            k, r["images"], 100 * r["free_px"] / max(r["fg_px"], 1), r["cand"], np.median(ar), np.percentile(ar, 90), np.median(asr)))
    json.dump(ex, open(os.path.join(ROOT, "work", "fg_missed.json"), "w"), indent=0)


if __name__ == "__main__":
    main()
