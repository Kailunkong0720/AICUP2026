# -*- coding: utf-8 -*-
"""灰階 hotspot：名額不變、組內用多視角一致性分數重選（10/27，規則在看測試結果前訂好）。

離線驗證（mvc_compare.py，留一場地、3 seed 平均，各 fold 各自排名）：
  fold 0 G02 遠拍 前 190 片對中 gbest8 179 → mvc 187；fold 1 G04 近拍 195 → 206 / 216；
  fold 2 G01/G03… 16 → 31 / 38（近拍 AP 0.627 → 0.905、遠拍 0.326 → 0.594）。混合（0.25～0.75）都不如 mvc 單獨。
基礎 = FINAL_submission_fg_col0.5t_gadq.json（Public 0.8798597）。只改灰階 hotspot 標籤，外框不動（標籤互換不影響前景裁切）。
  固定：EO 有 crack 的圖（54 張）完全不動（36 個 hotspot 用 crack 文字）
  名額：近拍（< 60 片面板）、密集（≥ 60 片）各自維持目前的 hotspot 數（gzoom 教訓：跨場景名額配置無法離線驗證）
  組內：依 field 由高到低選，每張圖最多 cap 個（目前最多 2 個）
用法：python mvc_gray_swaps.py [field=hot_gmvc] [w=1.0] [cap=2] [groups=close,dense]
  w < 1 → 分數 = (1 − w)·hot_gbest8 + w·field
"""
import json, os, sys, collections
import numpy as np
from p790_quota import match

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.join(ROOT, "FINAL_submission_fg_col0.5t_gadq.json")


def main(field, w, cap, groups):
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    reasons = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    S = json.load(open(BASE, encoding="utf-8"))
    gray = sorted(k for k in d if "/IR/" in k and not any(o.get("color") for o in d[k]))
    eoc = {k for k in gray if any(o["label"] == "crack" for o in S.get(k.replace("/IR/", "/EO/"), []))}
    rows = []                                   # (k, 物件索引, 分數, gbest8, 組別)
    for k in gray:
        js = [j for j, o in enumerate(d[k]) if "hot" in o]
        ix = [i for i, o in enumerate(S[k]) if o["label"] in ("solar_panel", "hotspot")]
        grp = "dense" if len(ix) >= 60 else "close"
        for a, b in match([S[k][i] for i in ix], [d[k][j]["points"] for j in js]).items():
            o = d[k][js[b]]
            s = (1 - w) * o["hot_gbest8"] + w * o[field]
            rows.append((k, ix[a], s, o["hot_gbest8"], grp))
    nobj = sum(1 for k in gray for o in S[k] if o["label"] in ("solar_panel", "hotspot"))
    print("灰階圖 %d 張、面板 %d、配對到分數 %d（EO 有 crack 的圖 %d 張不動）" % (len(gray), nobj, len(rows), len(eoc)))
    out = json.loads(json.dumps(S))
    total_in, total_out = [], []
    for grp in groups:
        cand = [r for r in rows if r[4] == grp and r[0] not in eoc]
        cur = {(r[0], r[1]) for r in cand if S[r[0]][r[1]]["label"] == "hotspot"}
        unmatched = sum(1 for k in gray if k not in eoc for i, o in enumerate(S[k]) if o["label"] == "hotspot"
                        and ("dense" if sum(1 for x in S[k] if x["label"] in ("solar_panel", "hotspot")) >= 60 else "close") == grp
                        and (k, i) not in cur)
        n = len(cur)
        chosen, per = set(), collections.Counter()
        for r in sorted(cand, key=lambda r: -r[2]):
            if len(chosen) >= n:
                break
            if per[r[0]] >= cap:
                continue
            chosen.add((r[0], r[1])); per[r[0]] += 1
        ins, outs = chosen - cur, cur - chosen
        sc = {(r[0], r[1]): r for r in cand}
        rk = {kj: i + 1 for i, kj in enumerate(sorted(sc, key=lambda kj: -sc[kj][2]))}
        g8 = {kj: i + 1 for i, kj in enumerate(sorted(sc, key=lambda kj: -sc[kj][3]))}
        print("\n[%s] 名額 %d（未配對到分數的現有 hotspot %d）→ 換進 %d / 換出 %d；每圖個數 %s" % (
            grp, n, unmatched, len(ins), len(outs), dict(collections.Counter(per.values()))))
        for tag, S_ in (("換進", ins), ("換出", outs)):
            for kj in sorted(S_, key=lambda kj: rk[kj]):
                r = sc[kj]
                print("   %s %-40s obj%-3d 新分數 %.3f（第 %d）gbest8 %.3f（第 %d）" % (tag, kj[0][-40:], kj[1], r[2], rk[kj], r[3], g8[kj]))
        for k, i in outs:
            o = out[k][i]; o["label"] = "solar_panel"; o.pop("reason", None)
        for k, i in ins:
            out[k][i]["label"] = "hotspot"; out[k][i]["reason"] = reasons["hotspot_eo_ok"]
        total_in += ins; total_out += outs
    # 格式檢查
    for k, v in out.items():
        for o in v:
            assert o["label"] in ("solar_panel", "hotspot", "crack") and 2 <= len(o["points"]) <= 100
            if o["label"] in ("hotspot", "crack"):
                assert (o.get("reason") or "").strip()
            else:
                assert "reason" not in o or not o["reason"]
    assert set(out) == set(S) and all(len(out[k]) == len(S[k]) for k in S)
    nh = lambda X: sum(1 for v in X.values() for o in v if o["label"] == "hotspot")
    tag = field.replace("hot_", "") + ("" if w == 1 else "w%g" % w) + ("" if cap == 2 else "c%d" % cap) + \
          ("" if len(groups) == 2 else "_" + groups[0])
    path = os.path.join(ROOT, "submission_TC_fg_%s.json" % tag)
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("\n→ %s；hotspot 總數 %d（原 %d）；共換 %d 片；格式通過" % (os.path.basename(path), nh(out), nh(S), len(total_in)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("field", "hot_gmvc"), float(o.get("w", 1.0)), int(o.get("cap", 2)), o.get("groups", "close,dense").split(","))
