# -*- coding: utf-8 -*-
"""conan-gpu 11/27：「外部判斷者 × dt」只加候選（CX）。
訊號 f3 = (rank dt_peak + rank PV-HSD YOLO11m 最強信心 + rank HSA R0 最大 logit) / 3（等權、事先固定、沒有依排行榜調）。
  證據：訓練 IR 用測試調色盤上色後的真標籤驗證（conan_synth_color_val.py）：AUC dt .861 → f3 .974、AP .053 → .436；
        三組場地 AUC .969 / .998 / .974（dt .845 / .918 / .942）。兩個外部模型都沒看過 AICUP 標籤。
候選：base（預設最終檔 A80）沒選的彩色面板，限制同 add_only2 的池（主版本 mix 名次 ≤ pool、偵測信心 ≥ 0.65），依 f3 由高到低，取前 k 片改標 hotspot。
不讀排行榜已知集（color_base.load）；理由句沿用最終檔彩色 hotspot 最常見那句（同 add_only2）。
11/28：fields=a.json,b.json,… 可換訊號（例：f4 = 再加 conan_pvpanel_all_scores.json）。
用法：python conan_cx_build.py k=20 [pool=1400] [base=FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json] [out=submission_..._CX20.json] [show=1]
"""
import collections, hashlib, json, os, sys
import numpy as np
import color_base
from fs_eval import color_hot
from mix_scores import pct_rank

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FIELDS = ["dt_dt_peak_scores.json", "conan_pvhsd_max_scores.json", "conan_hsa_r0_scores.json"]


def ranking(base, pool, fields=None):
    d, keys, sel, by = color_base.load()
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    cur, kj2obj = color_hot(S, d, sel, by)
    F = [json.load(open(os.path.join(HERE, f))) for f in (fields or FIELDS)]
    f3 = sum(pct_rank(np.array([x[k][str(j)] for k, j in keys])) for x in F) / len(F)
    mix = np.array([sel[k][j]["mix"] for k, j in keys]); o = np.argsort(-mix, kind="stable")
    mr = np.empty(len(keys), int); mr[o] = np.arange(1, len(keys) + 1)
    conf = np.array([d[k][j]["conf"] for k, j in keys])
    ok = [n for n in np.argsort(-f3, kind="stable")
          if mr[n] <= pool and conf[n] >= 0.65 and keys[n] not in cur and keys[n] in kj2obj]
    return [keys[n] for n in ok], S, cur, kj2obj, dict(zip(keys, f3)), dict(zip(keys, mr))


def main(k, pool, base, out, show, fields=None):
    L, S, cur, kj2obj, f3, mr = ranking(base, pool, fields)
    print("base %s：彩色 hotspot %d；池內可加 %d" % (base, len(cur), len(L)))
    if show:
        for a in range(0, min(len(L), 60), 20):
            s = L[a:a + 20]
            print("  第 %d–%d：f3 中位 %.3f、mix 名次中位 %d" % (a + 1, a + len(s), np.median([f3[x] for x in s]), np.median([mr[x] for x in s])))
    if out:
        reason = collections.Counter(S[kk][i].get("reason") for x in cur for kk, i in [kj2obj[x]]).most_common(1)[0][0]
        for x in L[:k]:
            kk, i = kj2obj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
        json.dump(S, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False)
        print("新增 %d → %s（SHA-256 %s）" % (min(k, len(L)), out, hashlib.sha256(open(os.path.join(ROOT, out), "rb").read()).hexdigest().upper()))
    return L


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("k", 20)), int(o.get("pool", 1400)), o.get("base", "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json"),
         o.get("out"), o.get("show", "1") == "1", o["fields"].split(",") if "fields" in o else None)
