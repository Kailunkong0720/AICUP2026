# -*- coding: utf-8 -*-
"""[fork-2] 新偵測器接進 CX 只加候選前的重疊檢查（12/01，主線要求）。只讀、不寫上傳檔。
CX 系列 = conan_cx_build.ranking：A80 沒選的彩色面板（mix 名次 ≤ 1400、信心 ≥ .65）依 f3 = rank(dt) + rank(PV-HSD YOLO11m) + rank(HSA R0) 排序。
  CX80 = A80 + f3 前 80；CX100 第 81–100 片 = f3 第 81–100（排行榜 CX100 < CX80 → 這 20 片多是爛片）。
檢查（tag = fork2_det_pipeline 的 tag；分數檔 work/fork2_pvhsd_<tag>_max_scores.json、work/fork2_pvhsd_avg<tag>_max_scores.json）：
  ① CX80 + 20（base = 最終檔 CX80），訊號換成：f3_new（偵測器換成新的）、f3_avg（兩偵測器排名平均）、f4（兩個偵測器都放）→ 前 20 和「CX100 第 81–100」重疊幾片（主線門檻：≥ 12 片 = 沒有新資訊，不交候選）
  ② A80 + 80 用 f3_avg / f3_new 重選 → 和 CX80 的 80 片差幾片
用法：python fork2_cx_overlap.py tag=l11
"""
import sys
import conan_cx_build as CB

A80 = "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json"
CX80 = "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json"
DT, PV, HS = CB.FIELDS


def main(tag):
    new, avg = "fork2_pvhsd_%s_max_scores.json" % tag, "fork2_pvhsd_avg%s_max_scores.json" % tag
    L0 = CB.ranking(A80, 1400)[0]
    cx80, bad = set(L0[:80]), set(L0[80:100])
    sets = {"f3_new": [DT, new, HS], "f3_avg": [DT, avg, HS], "f4": [DT, PV, new, HS]}
    print("CX80 = A80 + f3 前 80；CX100 第 81–100 片 = %d 片" % len(bad))
    for nm, F in sets.items():
        L = CB.ranking(CX80, 1400, F)[0]
        add = L[:20]
        print("① CX80 + 20（%s）：和 CX100 第 81–100 重疊 %d / 20%s" % (nm, len(set(add) & bad), "（≥ 12 → 不交）" if len(set(add) & bad) >= 12 else ""))
    for nm in ("f3_avg", "f3_new"):
        L = CB.ranking(A80, 1400, sets[nm])[0][:80]
        print("② A80 + 80（%s 重選）：和 CX80 相同 %d、不同 %d 片" % (nm, len(set(L) & cx80), 80 - len(set(L) & cx80)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("tag", "l11"))
