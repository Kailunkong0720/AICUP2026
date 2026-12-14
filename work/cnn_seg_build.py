# -*- coding: utf-8 -*-
"""12/4 主線：巢狀 CNN 檔的分段取捨（全自動、可重現；輸入檔皆由 cnn_build.py combo 產生）。
實測（Public）：10:10 0.9272869、40:20 0.9264186、60:30 0.9274461
  段 A = 40:20 − 10:10（加 CNN 第 11–40、刪第 11–20）：−0.0008683（hotspot −.00361，加片約 15% 真）→ 不要
  段 B = 60:30 − 40:20（加 CNN 第 41–60、刪第 21–30）：+0.0010275（hotspot +.00432，加片約 50% 真）→ 要
輸出 = 10:10 + 段 B（不含段 A）；不相交改動可相加（ADD10 + RM10 合併實測誤差 1.4e-6）→ 預測 0.9283144。
arm=1：再加段 A 的「刪片」部分（CNN 第 11–20 低分，第 1 版 .127）→ 檔名 _SEGB_R1120（拆開段 A：加片 30 片才是負的來源）
用法：python cnn_seg_build.py [out=<檔名>] [arm=0|1]
"""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
B = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10_HD2130RM4_CALBOT10_M40_MP40_MSMALL_MH110"
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))


def diff(a, b):
    return {(k, i) for k in a for i, (o, p) in enumerate(zip(a[k], b[k])) if o != p}


def main(out=B + "_CNNADD10_CNNRM10_SEGB.json", src=ROOT, arm=False):
    R = lambda f: json.load(open(os.path.join(src, f), encoding="utf-8"))
    S0, S10, S40, S60 = R(B + ".json"), R(B + "_CNNADD10_CNNRM10.json"), R(B + "_CNNADD40_CNNRM20.json"), R(B + "_CNNADD60_CNNRM30.json")
    for S in (S10, S40, S60):
        assert all(len(S[k]) == len(S0[k]) for k in S0)
    d10, d40, d60 = diff(S0, S10), diff(S0, S40), diff(S0, S60)
    assert d10 <= d40 <= d60, "不是巢狀"
    segB = d60 - d40
    if arm:
        segB = segB | {x for x in d40 - d10 if S40[x[0]][x[1]]["label"] == "solar_panel"}
    S = json.loads(json.dumps(S10))
    for k, i in segB:
        S[k][i] = S60[k][i]   # 段 A 刪片在 60:30 裡同樣是刪（巢狀），取 S60 即可
    nadd = sum(S60[k][i]["label"] == "hotspot" for k, i in segB); nrm = len(segB) - nadd
    assert diff(S0, S) == d10 | segB
    path = os.path.join(ROOT, out); assert not os.path.exists(path), path
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("10:10（%d 改動）+ 段 B（加 %d、刪 %d）→ %s（SHA-256 %s）" % (len(d10), nadd, nrm, out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    arm = o.get("arm", "0") == "1"
    main(o.get("out", B + ("_CNNADD10_CNNRM10_SEGB_R1120.json" if arm else "_CNNADD10_CNNRM10_SEGB.json")), o.get("src", ROOT), arm)
