# -*- coding: utf-8 -*-
"""12/2 晚 主線：12/3 上傳用的 6 個有依據的調整（都在最終檔 CALADD20 上）。全自動、可重現。
  FS3    ：所有方框 CNN 命中（r1 / r2 / r3 / hn，p ≥ .99）中，通過完整方框規則（sq_filter2.feats：框內比框線亮 ≥ 12、框外至少三邊亮）的面板 → 未選者改 hotspot
  CONS21 ：未選、未被已測批次涵蓋的彩色面板，在 PU / sup_llp / llp_cnn / sup_color5 四個模型的未選池百分位都 ≥ 前 200 名 → 改 hotspot
  RMABS9 ：已選、無方框，PU ≤ .003 且 sup_llp ≤ .38 且 llp_cnn ≤ .45 → 改回 solar
  GRAY2  ：灰階 LLP（gray_llp_scores.json）未選近拍（圖內面板 ≤ 40）p ≥ .4 → 改 hotspot（理由 = 灰階 hotspot 最常見句）
  GPS    ：灰階 solar_panel 寬 +0.2 px（gray_calib 三點最佳）
  COMBO  ：FS3 + GRAY2 + GPS
用法：python final_tweaks_1203.py
"""
import collections, hashlib, json, os, sys
import numpy as np, cv2
import color_base
from fs_eval import color_hot
from mix_scores import pct_rank
import sq_cnn_add as A
from sq_filter2 import feats
from gray_llp import gray_hot
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "repro", "codex_src"))
from edge_bias import shift_edges

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
_yy, _xx = np.mgrid[-4:5, -4:5]; DISK = (_yy ** 2 + _xx ** 2) <= 16
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"
FIN = P + "PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20.json"
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))


def save(S, tag):
    out = os.path.join(ROOT, FIN.replace(".json", "_%s.json" % tag)); assert not os.path.exists(out), out
    json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("  → %s（SHA-256 %s）" % (os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))


def main():
    d, keys, sel, by = color_base.load()
    S0 = L(FIN); cur, kj = color_hot(S0, d, sel, by)
    M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
    reason = collections.Counter(S0[kk][i].get("reason") for x in cur for kk, i in [kj[x]]).most_common(1)[0][0]
    def relabel(S, X, lab):
        for x in X:
            kk, i = kj[x]
            S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason} if lab == "hotspot" else {"label": "solar_panel", "points": S[kk][i]["points"]}
    # FS3
    full = {}
    for s in ("sq_cnn_hits.json", "sq_cnn_hits_r2.json", "sq_cnn_hits_r3.json", "sq_cnn_hits_hn.json"):
        for k, hs in json.load(open(os.path.join(HERE, s))).items():
            if not hs: continue
            g = cv2.cvtColor(cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1), cv2.COLOR_BGR2GRAY).astype(np.float32)
            gp = cv2.copyMakeBorder(g, 8, 8, 8, 8, cv2.BORDER_CONSTANT)
            for cx, cy, p in hs:
                if p < 0.99: continue
                if (gp[cy + 4:cy + 13, cx + 4:cx + 13][DISK] < 50).any():   # 12/2 修正（fork-3 發現）：中心 4 px 內有暗縫 = 接縫十字，不是方框
                    continue
                for sz in (8, 9, 10):
                    f = feats(g, cx, cy, sz)
                    if f is None: continue
                    inner, ring, ou = f
                    if inner - max(ring) >= 12 and sum((o - r >= 10 and o >= 120) for o, r in zip(ou, ring)) >= 3:
                        full.setdefault(k, []).append([cx, cy, p]); break
    PF = A.panels(full, sel, by)
    FS = sorted(x for x in PF if x not in cur and x in kj and d[x[0]][x[1]]["conf"] >= 0.65)
    print("FS：完整方框面板 %d（已選 %d）→ 新增 %d：%s" % (len(PF), sum(x in cur for x in PF), len(FS), FS))
    S = json.loads(json.dumps(S0)); relabel(S, FS, "hotspot"); save(S, "FS%d" % len(FS))
    # CONS
    SC = {n: json.load(open(os.path.join(HERE, f))) for n, f in [("pu", "pu_marker_scores.json"), ("llp", "sup_llp_scores.json"), ("cnn", "llp_cnn_scores.json"), ("sup5", "sup_color5_scores.json")]}
    g_ = lambda n, x: SC[n][x[0]][str(x[1])]
    ch = lambda f: color_hot(L(f), d, sel, by)[0]
    tested = set()
    for f, b in [(P + "PU80_RM80_SUPADD90_LLPADD20.json", P + "PU80_RM80_SUPADD90.json"), (P + "PU80_RM80_SUPADD120.json", P + "PU80_RM80_SUPADD90.json"),
                 (P + "F3OUT20.json", P[:-1] + ".json"), (P + "PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_BLOB20.json", P + "PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10.json"),
                 (P + "PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_CALADD40.json", FIN), (P + "PU80_RM80_SUPADD90_LLPRM15_GT120A15.json", P + "PU80_RM80_SUPADD90_LLPRM15.json")]:
        tested |= ch(f) - ch(b)
    U = [x for x in keys if x not in cur and x in kj and d[x[0]][x[1]]["conf"] >= 0.65 and x not in tested and x not in FS]
    R = {n: dict(zip(U, pct_rank(np.array([g_(n, x) for x in U])))) for n in SC}
    thr = 1 - 200 / len(U)
    CONS = sorted(x for x in U if all(R[n][x] >= thr for n in SC))
    print("CONS：四模型皆前 200 → %d" % len(CONS))
    S = json.loads(json.dumps(S0)); relabel(S, CONS, "hotspot"); save(S, "CONS%d" % len(CONS))
    # RMABS
    RM = sorted(x for x in cur if x not in M and g_("pu", x) <= 0.003 and g_("llp", x) <= 0.38 and g_("cnn", x) <= 0.45)
    print("RMABS：%d" % len(RM))
    S = json.loads(json.dumps(S0)); relabel(S, RM, "solar"); save(S, "RMABS%d" % len(RM))
    # GRAY2
    dd = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    col = {k for k, v in dd.items() if any(o.get("color") for o in v)}
    gk = sorted(k for k in dd if "/IR/" in k and k not in col)
    gcur, gkj = gray_hot(S0, dd, gk); GL = json.load(open(os.path.join(HERE, "gray_llp_scores.json")))
    greason = collections.Counter(S0[a][b].get("reason") for x in gcur for a, b in [gkj[x]]).most_common(1)[0][0]
    GR = sorted(x for x in gkj if x not in gcur and len(dd[x[0]]) <= 40 and GL["%s|%d" % x] >= 0.4)
    print("GRAY：%s（p %s）" % (GR, [round(GL["%s|%d" % x], 3) for x in GR]))
    def gray_add(S):
        for x in GR:
            a, b = gkj[x]; S[a][b] = {"label": "hotspot", "points": S[a][b]["points"], "reason": greason}
    S = json.loads(json.dumps(S0)); gray_add(S); save(S, "GRAY%d" % len(GR))
    # GPS
    def gps(S):
        n = 0
        for k in S:
            if "/IR/" not in k or k in col: continue
            for i, o in enumerate(S[k]):
                if o["label"] != "solar_panel": continue
                p = shift_edges(o["points"], -0.1, 0.1, 0.0, 0.0)
                S[k][i] = dict(o, points=[[round(float(np.clip(x, 0, 640)), 2), round(float(np.clip(y, 0, 512)), 2)] for x, y in p]); n += 1
        return n
    S = json.loads(json.dumps(S0)); print("GPS：灰階 solar %d 片" % gps(S)); save(S, "GPS")
    # COMBO
    S = json.loads(json.dumps(S0)); relabel(S, FS, "hotspot"); gray_add(S); gps(S); save(S, "COMBO")


if __name__ == "__main__":
    main()
