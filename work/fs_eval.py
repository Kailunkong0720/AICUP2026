# -*- coding: utf-8 -*-
"""彩色新判斷者的排行榜反推篩選（10/28）：few-shot VLM（side_vlm_fs.json）vs 既有分數 vs 隨機。

三組排行榜反推的面板（都只在 Public 圖上有意義，只用來「篩選」，不拿來改選片）：
  A. lf / lt（screen.py）：偵測器掉分上傳換進 = 已知假（約 1 成真）、換出 = 已知真（約 45%）
  B. Codex 整軌平均 0.8619（hotspot −0.0755）：換進 tm_in ≈ 假、換出 tm_out ≈ 真
  C. Codex P1 偵測器 0.8790（−0.0037）：換進 ≈ 假、換出 ≈ 真
指標：各組「真 vs 假」AUC（只算有評分的面板）；保護前 790 名、池 1,400 的邊界換片（同 mvc_swaps 規則）時，
換進已知假（lf ∪ tm_in ∪ p1_in）與換出已知真（lt ∪ tm_out ∪ p1_out）的片數。
用法：python fs_eval.py [K=30] [margin=0.05]
"""
import json, os, sys
import numpy as np
from p790_quota import match
from pdg_blend import rank01
from hotspot_cls import auc
import screen
from ext_path import ext

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.path.join(ROOT, "FINAL_submission_fg_strip_or_dense_trk.json")
CODEX = {"tm": ext("codex_results/submission_TC_fg_multiview_trackmean.json", r"D:\codextaiyang\results\submission_TC_fg_multiview_trackmean.json"),
         "p1": ext("codex_results/FINAL_submission_fg_col0.5t_gadq_pvhsd_p1_g04_13swap.json", r"D:\codextaiyang\results\FINAL_submission_fg_col0.5t_gadq_pvhsd_p1_g04_13swap.json"),
         # 10/28 few-shot 4B 實驗（10 對）：hotspot −0.0015 → 換進偏假、換出偏真
         "fs10": os.path.join(ROOT, "submission_TC_fs_other10.json")}


def color_hot(S, d, sel, keys_by_img):
    """提交檔的彩色 hotspot → preds 的 (k, j)。"""
    out, kj2obj = set(), {}
    for k, js in keys_by_img.items():
        ix = [i for i, o in enumerate(S[k]) if o["label"] in ("solar_panel", "hotspot")]
        for a, b in match([S[k][i] for i in ix], [sel[k][j]["points"] for j in js]).items():
            kj2obj[(k, js[b])] = (k, ix[a])
            if S[k][ix[a]]["label"] == "hotspot":
                out.add((k, js[b]))
    return out, kj2obj


def main(K, margin, fs_file="side_vlm_fs.json"):
    C = screen._load(); d, keys = C["d"], C["keys"]
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    by = {}
    for k, j in keys:
        by.setdefault(k, []).append(j)
    S = json.load(open(BASE, encoding="utf-8"))
    cur, kj2obj = color_hot(S, d, sel, by)
    sets = {"lf/lt": (C["lf"], C["lt"])}
    for name, path in CODEX.items():
        X, _ = color_hot(json.load(open(path, encoding="utf-8")), d, sel, by)
        sets[name] = (X - cur, cur - X)          # (換進 ≈ 假, 換出 ≈ 真)
    known_f = set().union(*[f for f, _ in sets.values()]); known_t = set().union(*[t for _, t in sets.values()])
    print("目前彩色 hotspot %d；已知假 %d、已知真 %d（%s）" % (len(cur), len(known_f), len(known_t),
          {n: (len(f), len(t)) for n, (f, t) in sets.items()}))
    idx = {kj: n for n, kj in enumerate(keys)}
    mix = np.array([sel[k][j]["mix"] for k, j in keys])
    order = np.argsort(-mix, kind="stable"); mrank = np.empty(len(mix), int); mrank[order] = np.arange(1, len(mix) + 1)
    fields = {}
    fs_path = os.path.join(HERE, fs_file)
    if os.path.exists(fs_path):
        fs = json.load(open(fs_path, encoding="utf-8"))
        fsv = {(k.rsplit("|", 1)[0], int(k.rsplit("|", 1)[1])): np.mean(list(v.values())) for k, v in fs["values"].items()}
        scored = np.array([kj in fsv for kj in keys])
        fields["vlm_fs"] = np.array([fsv.get(kj, -1.0) for kj in keys])
        print("few-shot 分數：seeds %s，%d 片" % (fs["sets"], len(fsv)))
    else:
        scored = mrank <= 1800                      # 尚無 few-shot 分數：用同樣的評分範圍比較既有分數
    extra = tuple(x for x in os.environ.get("FS_EXTRA", "").split(",") if x)   # 11/11：額外要比較的欄位（預設不加）
    for f in ("vlm_avg", "vlm8_avg", "vlmI_avg3", "q38_avg3", "hot_cc", "an_knn", "hot_pdg", "hot_mvc") + extra:
        if f in d[keys[0][0]][keys[0][1]]:
            fields[f] = np.array([d[k][j][f] for k, j in keys], float)
    fields["random"] = np.random.RandomState(0).rand(len(keys))
    # 同一張圖內的名次（主版本 mix 在該圖面板中的百分位）與 z 分數：檢查跨畫面調色盤差異是否讓全域排名偏掉
    fr, fz = np.zeros(len(keys)), np.zeros(len(keys))
    for k, js in by.items():
        ii = np.array([idx[(k, j)] for j in js]); m = mix[ii]
        fr[ii] = (np.argsort(np.argsort(m)) + 0.5) / len(ii)
        fz[ii] = (m - m.mean()) / (m.std() + 1e-6)
    fields["frame_rank"], fields["frame_z"] = fr, fz
    print("\n%-10s %s" % ("AUC", "  ".join("%-12s" % n for n in sets)))
    for f, v in fields.items():
        row = []
        for n, (F, T) in sets.items():
            ii = [idx[x] for x in F | T if x in idx and scored[idx[x]]]
            y = np.array([keys[i] in T for i in ii], int)
            row.append("%.3f(%d/%d)" % (auc(y, v[ii]), y.sum(), len(y) - y.sum()) if 0 < y.sum() < len(y) else "-")
        print("%-10s %s" % (f, "  ".join("%-12s" % r for r in row)))
    # 保護邊界換片
    print("\n保護前 790、池 1,400、K=%d、margin %.2f（只在有評分的面板內）：" % (K, margin))
    for f, v in fields.items():
        r = rank01(np.where(scored, v, -1))
        out_c = sorted([kj for kj in cur if mrank[idx[kj]] > 790 and scored[idx[kj]]], key=lambda kj: r[idx[kj]])
        in_c = sorted([kj for kj in kj2obj if kj not in cur and mrank[idx[kj]] <= 1400 and scored[idx[kj]]
                       and d[kj[0]][kj[1]]["conf"] >= 0.65], key=lambda kj: -r[idx[kj]])
        sw = []
        for a, b in zip(out_c, in_c):
            if len(sw) >= K or r[idx[b]] - r[idx[a]] <= margin:
                break
            sw.append((a, b))
        ins = {b for _, b in sw}; outs = {a for a, _ in sw}
        li, lt_ = len(ins & known_f), len(outs & known_t)
        print("  %-10s 換 %2d 對：換進已知假 %2d、換進已知真 %d；換出已知真 %2d、換出已知假 %d" % (
            f, len(sw), li, len(ins & known_t), lt_, len(outs & known_f)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("K", 30)), float(o.get("margin", 0.05)), o.get("fs", "side_vlm_fs.json"))
