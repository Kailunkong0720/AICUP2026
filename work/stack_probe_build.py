# -*- coding: utf-8 -*-
"""12/3 的四個疊加測試檔（原本在終端機臨時產生，12/10 補成腳本，供第 60 步的批次比對重建用）。全自動：刪片名單 = 兩個既有檔案的差。
  M40_MP40        ：M40 再刪「CALBOT10 → CALBOT10_MP40」的名單
  M40_MSMALL      ：M40 再刪「CALBOT10 → CALBOT10_MSMALL」的名單
  M40_MP40_MORIG15：M40_MP40 再刪「M40 → M40_MORIG15」的名單
  M40_MP40_MS60   ：M40_MP40 再刪「M40 → M40_MS60」的名單
前置：mlp_split_rm_build.py、mlp_split2_build.py。用法：python stack_probe_build.py [outdir=<資料夾，預設專案根目錄>]
"""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
o = dict(a.split("=", 1) for a in sys.argv[1:]); OUT = o.get("outdir", ROOT)
CB = ("submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10"
      "_HD2130RM4_CALBOT10")
made = {}


def load(f):
    return made[f] if f in made else json.load(open(os.path.join(ROOT, f), encoding="utf-8"))


def stack(base, a, b, name):
    S, A, B = json.loads(json.dumps(load(base))), load(a), load(b); n = 0
    for k in A:
        assert len(A[k]) == len(B[k]) == len(S[k]), k
        for i, (x, y) in enumerate(zip(A[k], B[k])):
            if x["label"] == "hotspot" and y["label"] == "solar_panel":
                assert S[k][i]["points"] == x["points"]
                if S[k][i]["label"] == "hotspot":
                    S[k][i] = {"label": "solar_panel", "points": S[k][i]["points"]}; n += 1
    made[name] = S; p = os.path.join(OUT, name); assert not os.path.exists(p), "檔名已存在：" + p
    json.dump(S, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("刪 %d → %s（SHA-256 %s）" % (n, name, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    M = CB + "_M40"
    stack(M + ".json", CB + ".json", CB + "_MP40.json", M + "_MP40.json")
    stack(M + ".json", CB + ".json", CB + "_MSMALL.json", M + "_MSMALL.json")
    stack(M + "_MP40.json", M + ".json", M + "_MORIG15.json", M + "_MP40_MORIG15.json")
    stack(M + "_MP40.json", M + ".json", M + "_MS60.json", M + "_MP40_MS60.json")
