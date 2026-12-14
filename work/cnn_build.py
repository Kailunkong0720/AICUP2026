# -*- coding: utf-8 -*-
"""12/3 主線：用 DLLP-CNN（work/dllp_cnn.py；12/3 留出 10 批等級相關 .745，MLP −.54）選片。全自動、可重現。
  CNNRM<k> ：base 已選、無方框的彩色 hotspot 中，DLLP-CNN（全批次 5 seed）分數最低 k 片 → 改回 solar_panel
  CNNADD<k>：base 未選、偵測 conf ≥ .65 的彩色面板中，分數最高 k 片 → 改 hotspot（理由 = base 最常見句）
  order=cons（預設）：兩版都要同意 —— 刪片依 max(全批次版, 留出版 dllp_cnn_val.npy) 由低到高、加片依 min(兩版) 由高到低；
  order=fit：只用全批次版。留出版沒看過 12/3 批次，兩版都低 / 都高才算穩。
用法：python cnn_build.py [base=<提交檔>] [rm=10,20] [add=10,20] [order=cons] [combo=40:20,60:30] [dry=0]
  combo=ka:kr：同一檔加前 ka 片、刪後 kr 片（12/4 主線；ADD10+RM10 實測 0.9272869 = 兩者相加）
"""
import collections, hashlib, json, os, sys
import numpy as np
import color_base
from fs_eval import color_hot
import sq_cnn_add as A
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_"
BASE = P + "PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10_HD2130RM4_CALBOT10_M40_MP40_MSMALL_MH110.json"
L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))


def main(base=BASE, rm="10,20", add="10,20", dry=False, order="cons", combo=""):
    d, keys, sel, by = color_base.load()
    SC = json.load(open(os.path.join(HERE, "dllp_cnn_scores.json"))); g = lambda x: SC[x[0]][str(x[1])]
    vp = os.path.join(HERE, "dllp_cnn_val.npy")
    V = dict(zip(keys, np.load(vp).tolist())) if os.path.exists(vp) else {}
    M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by))
    S0 = L(base); cur, kj = color_hot(S0, d, sel, by)
    reason = collections.Counter(S0[kk][i].get("reason") for x in cur for kk, i in [kj[x]]).most_common(1)[0][0]
    lo = (lambda x: max(g(x), V[x])) if order == "cons" else g; hi = (lambda x: min(g(x), V[x])) if order == "cons" else g
    R = sorted([x for x in cur if x not in M and x in kj], key=lo)
    U = sorted([x for x in keys if x not in cur and x in kj and d[x[0]][x[1]]["conf"] >= 0.65], key=lambda x: -hi(x))
    print("已選無方框 %d 片（CNN 中位 %.3f）、未選候選 %d 片" % (len(R), np.median([g(x) for x in R]), len(U)))
    def save(S, tag):
        out = os.path.join(ROOT, base.replace(".json", "_%s.json" % tag))
        if dry: print("  （dry）", tag); return
        assert not os.path.exists(out), out
        json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
        print("  → %s（SHA-256 %s）" % (os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))
    for c in [v for v in combo.split(",") if v]:            # 12/4：同時加前 ka、刪後 kr → base_CNNADD{ka}_CNNRM{kr}
        ka, kr = map(int, c.split(":")); XA, XR = U[:ka], R[:kr]
        print("CNNADD%d_CNNRM%d：加段 %d–%d 平均 %.3f、刪段 11–%d 平均 %.3f" % (ka, kr, 11, ka, np.mean([hi(x) for x in XA[10:]]) if ka > 10 else 0, kr, np.mean([lo(x) for x in XR[10:]]) if kr > 10 else 0))
        S = json.loads(json.dumps(S0))
        for x in XA:
            kk, i = kj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
        for x in XR:
            kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
        save(S, "CNNADD%d_CNNRM%d" % (ka, kr))
    prev = 0
    for k in [int(v) for v in rm.split(",") if v]:
        X = R[:k]; seg = R[prev:k]; prev = k
        print("CNNRM%d：CNN %.3f–%.3f（平均 %.3f；這段 %.3f）留出版平均 %.3f" % (k, g(X[0]), g(X[-1]), np.mean([g(x) for x in X]), np.mean([g(x) for x in seg]),
              np.mean([V.get(x, np.nan) for x in X])))
        S = json.loads(json.dumps(S0))
        for x in X:
            kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
        save(S, "CNNRM%d" % k)
    prev = 0
    for k in [int(v) for v in add.split(",") if v]:
        X = U[:k]; seg = U[prev:k]; prev = k
        print("CNNADD%d：CNN %.3f–%.3f（平均 %.3f；這段 %.3f）留出版平均 %.3f" % (k, g(X[0]), g(X[-1]), np.mean([g(x) for x in X]), np.mean([g(x) for x in seg]),
              np.mean([V.get(x, np.nan) for x in X])))
        S = json.loads(json.dumps(S0))
        for x in X:
            kk, i = kj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
        save(S, "CNNADD%d" % k)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", BASE), o.get("rm", "10,20"), o.get("add", "10,20"), o.get("dry", "0") == "1", o.get("order", "cons"), o.get("combo", ""))
