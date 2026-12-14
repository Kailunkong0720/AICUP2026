# -*- coding: utf-8 -*-
"""想法 D：排行榜高分選片版本投票（11/5）。只動彩色 hotspot 標籤，外框不動，總數維持 900。
版本與 Public 分數（Codex 報告，都在加外框修正之前）：
  a0257 / a025 / a0225 top17 0.8749573、a020 top17 0.8747786、a025 top16 0.8747777、a025 top18 0.8745767、a030 top17 0.8745749、
  a0257 rot90tta top17 0.8743321、舊 top17 0.8740185
規則：每片面板得票數；前 900 片（同票時目前選中優先，其次 mix 名次）。
用法：python vote_select.py [out=submission_TC_vote.json]
"""
import json, os, sys, hashlib, collections
import numpy as np
import color_pu as CP
import fs_eval as FE

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = __import__("ext_path").dev(r"D:\codextaiyang\results")
FILES = {"a0257t17": 0.8749573, "a025t17": 0.8749573, "a0225t17": 0.8749573, "a020t17": 0.8747786, "a025t16": 0.8747777,
         "a025t18": 0.8745767, "a030t17": 0.8745749, "rot90": 0.8743321, "oldt17": 0.8740185}
NAME = {"a0257t17": "submission_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json",
        "a025t17": "submission_pv_pairwise_bceckpt_a025_top17swaps_protected790_pool1400.json",
        "a0225t17": "submission_pv_pairwise_bceckpt_a0225_top17swaps_protected790_pool1400.json",
        "a020t17": "submission_pv_pairwise_bceckpt_a020_top17swaps_protected790_pool1400.json",
        "a025t16": "submission_pv_pairwise_bceckpt_a025_top16swaps_protected790_pool1400.json",
        "a025t18": "submission_pv_pairwise_bceckpt_a025_top18swaps_protected790_pool1400.json",
        "a030t17": "submission_pv_pairwise_bceckpt_a030_top17swaps_protected790_pool1400.json",
        "rot90": "submission_pv_pairwise_bceckpt_a0257_rot90tta_top17swaps_protected790_pool1400.json",
        "oldt17": "submission_pv_palette_pairwise_bceckpt_top17swaps_protected790.json"}


def main(out):
    I = CP.base_info(); keys, cur, mrank, kj2obj, S = I["keys"], I["cur"], I["mrank"], I["kj2obj"], I["S"]
    idx = {kj: n for n, kj in enumerate(keys)}
    votes = collections.Counter(); sets = {}
    for n, f in NAME.items():
        X, _ = FE.color_hot(json.load(open(os.path.join(R, f), encoding="utf-8")), I["d"], I["sel"], I["by"])
        sets[n] = X
        for kj in X:
            votes[kj] += 1
        print("%-9s Public %.7f：彩色 %d 片；和最終檔差 %d 片" % (n, FILES[n], len(X), len(X ^ cur) // 2))
    print("得票分布：%s" % dict(sorted(collections.Counter(votes.values()).items())))
    new = set(sorted(votes, key=lambda kj: (-votes[kj], kj not in cur, mrank[idx[kj]]))[:900])
    ins, outs = new - cur, cur - new
    kf = set().union(*[f for f, _ in I["groups"].values()]); kt = set().union(*[t for _, t in I["groups"].values()])
    print("投票結果和最終檔差 %d 對：換進已知假 %d、已知真 %d；換出已知真 %d、已知假 %d" % (
        len(ins), len(ins & kf), len(ins & kt), len(outs & kt), len(outs & kf)))
    for kj in sorted(ins):
        print("   進 %s j%-3d 票 %d 名次 %d" % (kj[0][-12:-4], kj[1], votes[kj], mrank[idx[kj]]))
    for kj in sorted(outs):
        print("   出 %s j%-3d 票 %d 名次 %d" % (kj[0][-12:-4], kj[1], votes[kj], mrank[idx[kj]]))
    if not ins:
        print("→ 投票結果和最終檔相同，不產生檔案"); return
    reasons = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    res = json.loads(json.dumps(S))
    for kj in outs:
        k, i = kj2obj[kj]; res[k][i]["label"] = "solar_panel"; res[k][i].pop("reason", None)
    for kj in ins:
        k, i = kj2obj[kj]; res[k][i]["label"] = "hotspot"; res[k][i]["reason"] = reasons["hotspot_eo_ok"]
    p = os.path.join(ROOT, out)
    json.dump(res, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(p, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("out", "submission_TC_vote.json"))
