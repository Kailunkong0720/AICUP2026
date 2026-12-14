# -*- coding: utf-8 -*-
"""conan-gpu 11/27：已上傳「只加」檔的增量片段，在已知集（排行榜反推，只評估）上的真 / 假數 → 校正已知集比例和實際排行榜結果的關係。
每組 = (新檔, 舊檔)：新增的彩色 hotspot 面板 = color_hot(新) − color_hot(舊)。
用法：python conan_known_calib.py
"""
import json, os
import syn_eval as SE
from fs_eval import color_hot

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
PAIRS = [  # (名稱, 新檔, 舊檔, 排行榜 hotspot 變化)
    ("HDTA20（1–20）", "FINAL_submission_AUTO_OBBT_EOP_FF26LI_HDTA20.json", "FINAL_submission_AUTO_OBBT_EOP_FF26LI.json", None),
    ("A40 − A20（21–40）", "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A40.json", "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A20.json", None),
    ("A60 − A40（41–60）", "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A60.json", "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A40.json", None),
    ("A80 − A60（61–80）", "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json", "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A60.json", None),
    ("HDTA100 − HDTA80（81–100）", "submission_AUTO_OBBT_EOP_FF26LI_HDTA100.json", "submission_AUTO_OBBT_EOP_FF26LI_HDTA80.json", None),
    ("F3S_GATE − HDTA80", "submission_AUTO_OBBT_EOP_FF26LI_F3S_GATE.json", "submission_AUTO_OBBT_EOP_FF26LI_HDTA80.json", -0.00353),
    ("F3S_KNN − HDTA80", "submission_AUTO_OBBT_EOP_FF26LI_F3S_KNN.json", "submission_AUTO_OBBT_EOP_FF26LI_HDTA80.json", -0.00194),
]


def main():
    C_, d, keys, sel, by, KT, KF = SE.known()
    for name, new, old, dh in PAIRS:
        pn, po = os.path.join(ROOT, new), os.path.join(ROOT, old)
        if not (os.path.exists(pn) and os.path.exists(po)):
            print("%-28s 缺檔（%s / %s）" % (name, os.path.exists(pn), os.path.exists(po))); continue
        a, _ = color_hot(json.load(open(pn, encoding="utf-8")), d, sel, by)
        b, _ = color_hot(json.load(open(po, encoding="utf-8")), d, sel, by)
        add, rem = a - b, b - a
        print("%-28s 新增 %3d（已知真 %2d、已知假 %2d、未知 %2d）移除 %d %s" % (
            name, len(add), len(add & KT), len(add & KF), len(add - KT - KF), len(rem), "" if dh is None else "｜排行榜 hotspot %+.5f" % dh), flush=True)


if __name__ == "__main__":
    main()
