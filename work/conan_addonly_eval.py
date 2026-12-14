# -*- coding: utf-8 -*-
"""conan-gpu 11/27：新分數檔在「只加不換」（add_only2.cand_list，和 HDTA80 同一個候選公式）下的離線評估，不寫任何提交檔。
對每個分數檔：候選清單前 k 片中「排行榜反推已知真 / 已知假」的數量（已知集只評估、不選片），和 dt_peak 前 k 片的重疊。
用法：python conan_addonly_eval.py fields=a.json,b.json [base=submission_AUTO_OBBT_EOP_FF26LIS.json] [ks=20,40,60,80,100]
"""
import os, sys
import syn_eval as SE
import add_only2 as A

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def main(fields, base, ks):
    C_, d, keys, sel, by, KT, KF = SE.known()
    ref = A.cand_list("dt_dt_peak_scores.json", base)[0]
    print("base=%s；已知真 %d、已知假 %d" % (base, len(KT), len(KF)))
    print("%-34s %s" % ("分數檔", "  ".join("前%-3d 真/假/重疊dt" % k for k in ks)))
    for f in ["dt_dt_peak_scores.json"] + [x for x in fields if x != "dt_dt_peak_scores.json"]:
        L = A.cand_list(f, base)[0]
        cells = []
        for k in ks:
            s = L[:k]
            cells.append("%3d/%3d/%3d     " % (len(set(s) & KT), len(set(s) & KF), len(set(s) & set(ref[:k]))))
        print("%-34s %s" % (f.replace("_scores.json", ""), "  ".join(cells)), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main([x for x in o.get("fields", "").split(",") if x], o.get("base", "submission_AUTO_OBBT_EOP_FF26LIS.json"),
         [int(x) for x in o.get("ks", "20,40,60,80,100").split(",")])
