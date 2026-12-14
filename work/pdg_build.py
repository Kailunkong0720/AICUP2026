# -*- coding: utf-8 -*-
"""palette-DG 混合候選檔（10/22）：彩色選片 = (1 − w) × rank(主版本 mix) + w × rank(field)，前 900。
做法：把混合分數寫成欄位 pdgb<w×100>（preds_test_tta.json）→ build_variant.py（color=該欄位，灰階 = 主版本 g20r / hot_gbest8）
→ EO 換成 eoFixA 的（IR 外框和主版本相同）→ ../submission_TC_<tag><w×100>_eoFixA.json。
用法：python pdg_build.py field=hot_pdg w=0.25,0.35,0.5 [tag=pdg]
"""
import json, os, subprocess, sys
import numpy as np
from pdg_blend import rank01

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable


def main(field, ws, tag, protect=0, pool=0):
    p = os.path.join(HERE, "preds_test_tta.json")
    d = json.load(open(p, encoding="utf-8"))
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    keys = [(k, j) for k, v in d.items() for j, o in enumerate(v) if o.get("color")]
    mix = np.array([sel[k][j]["mix"] for k, j in keys])
    f = np.array([d[k][j][field] for k, j in keys])
    names = []
    for w in ws:
        name = "%s%02d" % (tag, round(w * 100))
        s = (1 - w) * rank01(mix) + w * rank01(f)
        # 偵測信心 < 0.65（thresholds.json 的 solar_panel 門檻）的面板主版本不輸出成 solar_panel：
        # 維持主版本標籤（原本是 hotspot 就固定保留、不是就不選），和 Codex 候選的做法一致，物件數不變
        low = np.array([d[k][j]["conf"] < 0.65 for k, j in keys])
        was = np.array([sel[k][j].get("hot") == 1.0 for k, j in keys])
        s = np.where(low, np.where(was, 2.0, -1.0), s)
        # 10/23 排行榜：50% 掉 0.036，多換出的多是主版本前 600 名的真 hotspot、多換進的多是 1,300 名以後的假的
        # → protect=K：主版本 mix 前 K 名固定保留；pool=N：只有主版本前 N 名可以換進（只在邊界附近重排）
        if protect or pool:
            order = np.argsort(-mix, kind="stable")
            mrank = np.empty(len(mix), int); mrank[order] = np.arange(1, len(mix) + 1)
            if protect:
                s = np.where((mrank <= protect) & ~low, 3.0, s)
            if pool:
                s = np.where((mrank > pool) & ~(low & was), -1.0, s)
        for (k, j), x in zip(keys, s):
            d[k][j]["b_" + name] = round(float(x), 7)
        names.append(name)
    tmp = p + ".tmp"
    json.dump(d, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(tmp, p)
    A = json.load(open(os.path.join(ROOT, "submission_TC_consq_eoFixA.json"), encoding="utf-8"))
    hot = lambda S: {(k, json.dumps(o["points"])) for k in S for o in S[k] if o["label"] == "hotspot"}
    for name in names:
        r = subprocess.run([PY, "build_variant.py", name, "color=b_" + name, "w=1"], cwd=HERE, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        line = [x for x in r.stdout.splitlines() if "submission_TC" in x]
        G = json.load(open(os.path.join(ROOT, "submission_TC_%s_eoL.json" % name), encoding="utf-8"))
        out = {k: (A[k] if "/EO/" in k else G[k]) for k in A}
        json.dump(out, open(os.path.join(ROOT, "submission_TC_%s_eoFixA.json" % name), "w", encoding="utf-8"),
                  ensure_ascii=False, allow_nan=False)
        os.remove(os.path.join(ROOT, "submission_TC_%s_eoL.json" % name))
        print("%s：%s｜和 eoFixA 換 %d" % (name, line[-1].strip() if line else r.stderr[-300:], len(hot(out) - hot(A))))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("field", "hot_pdg"), [float(x) for x in o.get("w", "0.25").split(",")], o.get("tag", "pdg"),
         int(o.get("protect", 0)), int(o.get("pool", 0)))
