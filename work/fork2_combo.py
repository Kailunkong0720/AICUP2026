# -*- coding: utf-8 -*-
"""[fork-2] 彩色 hotspot 組合判斷者（11/25 晚，使用者指派；只用 CPU）。
目的：單一新判斷者在名次邊界都接近隨機（已知集 AUC .58～.71），把「彼此相關不高、各有驗證證據」的判斷者等權平均，降低雜訊。
成員（事先固定，不用已知集調權重 —— 已知集只評估、不挑片、不選設定以外的東西）：
  pdg  = hot_pdg（Codex palette-DG 3 seed，排行榜驗證過 +0.0030；目前最終檔選片公式的成員）
  vitl = DINOv3 ViT-L/16 凍結特徵 + 線性（dino3_probe_vitl_scores.json；留出 G04 上色 AP .835）
  self = DINOv3 ViT-L 自我訓練交叉擬合（dino3_self_both_scores.json；真實彩色、偽標籤 = 目前選片）
  其他（有檔案才加）：lpft = LP-FT 全資料 seed 平均（lpft_vitl_e1s*_scores.json）、inp = INP-Former（inp_scores.json）、
                      conan_* = 遠端大模型（conan_*_scores.json）
組合 = 各成員百分位排名的平均。選片用目前最終檔的公式（Codex protected790）：
  s = 0.75 × rank(主版本 mix) + 0.25 × rank(組合)，mix 前 790 名保留、只有前 1,400 名可換進、偵測信心 < 0.65 維持原標籤，取前 900；
  換片 = 「組合公式 vs 用 hot_pdg 重現的公式」的差（只歸因於組合），套到最終檔（外框不動、理由用彩色 hotspot 共用句）。
輸出：work/fork2_combo_<名>_scores.json、草稿 work/fork2_submission_<名>.json、換片清單 work/fork2_swaps_<名>.csv
用法：python fork2_combo.py [write=名1,名2]
"""
import collections, csv, glob, hashlib, json, os, sys
import numpy as np
from pdg_blend import rank01
from pdg3_build import select
import syn_eval as SE
from fs_eval import color_hot
from hotspot_cls import auc

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = "FINAL_submission_AUTO_OBBT_EOP.json"


def load_field(path, keys):
    v = json.load(open(os.path.join(HERE, path), encoding="utf-8"))
    return np.array([v[k][str(j)] for k, j in keys], float)


def judges(d, keys):
    J = {"pdg": np.array([d[k][j]["hot_pdg"] for k, j in keys], float),
         "vitl": load_field("dino3_probe_vitl_scores.json", keys),
         "self": load_field("dino3_self_both_scores.json", keys)}
    lp = sorted(glob.glob(os.path.join(HERE, "lpft_vitl_e1s*_scores.json")))
    if lp:
        J["lpft"] = np.mean([rank01(load_field(os.path.basename(p), keys)) for p in lp], 0)
        print("LP-FT 分數檔 %d 個：%s" % (len(lp), [os.path.basename(p) for p in lp]))
    if os.path.exists(os.path.join(HERE, "inp_scores.json")):
        J["inp"] = load_field("inp_scores.json", keys)
    for p in sorted(glob.glob(os.path.join(HERE, "conan_*_scores.json"))):
        J[os.path.basename(p)[6:-12]] = load_field(os.path.basename(p), keys)
    # 11/26：本機 5070 Ti 重做的 DINOv3 7B（fork2_vit7b.py）：線性 + 自我訓練 both
    for p, n in (("fork2_probe_vit7b_scores.json", "p7b"), ("fork2_self_vit7b_both_scores.json", "s7b")):
        if os.path.exists(os.path.join(HERE, p)):
            J[n] = load_field(p, keys)
    return J


def main(write=()):
    C, d, keys, sel, by, KT, KF = SE.known()
    J = judges(d, keys)
    R = {n: rank01(v) for n, v in J.items()}
    mix = np.array([sel[k][j]["mix"] for k, j in keys])
    order = np.argsort(-mix, kind="stable"); mrank = np.empty(len(mix), int); mrank[order] = np.arange(1, len(mix) + 1)
    lab = np.array([1 if x in KT else (0 if x in KF else -1) for x in keys])
    m_all = lab >= 0; m_bd = m_all & (mrank > 600) & (mrank <= 1600)
    print("已知真 %d / 已知假 %d；其中名次 601～1600（邊界）真 %d / 假 %d" % ((lab == 1).sum(), (lab == 0).sum(),
          ((lab == 1) & m_bd).sum(), ((lab == 0) & m_bd).sum()))
    names = list(R)
    print("\n判斷者等級相關：")
    print("        " + "".join("%7s" % n[:6] for n in names))
    for a in names:
        print("%-8s" % a[:8] + "".join("%7.2f" % np.corrcoef(R[a], R[b])[0, 1] for b in names))
    combos = collections.OrderedDict()
    combos["pdg+vitl"] = ["pdg", "vitl"]
    combos["pdg+self"] = ["pdg", "self"]
    combos["pdg+vitl+self"] = ["pdg", "vitl", "self"]
    extra = [n for n in names if n not in ("pdg", "vitl", "self")]
    if extra:
        combos["all"] = names
        if "lpft" in names:
            combos["pdg+lpft+self"] = ["pdg", "lpft", "self"]
    S0 = json.load(open(os.path.join(ROOT, BASE), encoding="utf-8"))
    cur, kj2obj = color_hot(S0, d, sel, by)
    rep = select(d, sel, keys, J["pdg"])
    print("\n重現檢查：公式 vs 最終檔 差 %d / %d（之前已知 20 / 20）" % (len(rep - cur), len(cur - rep)))
    print("\n%-16s %7s %7s｜%s" % ("判斷者 / 組合", "AUC全", "AUC邊界", "保護公式換片（換出∩已知真/假｜換進∩已知假/真｜估 ΔTP）"))
    rows = [(n, R[n]) for n in names] + [(c, np.mean([R[n] for n in mem], 0)) for c, mem in combos.items()]
    out = {}
    for n, g in rows:
        nxt = select(d, sel, keys, g)
        gi = {x: v for x, v in zip(keys, g)}
        o_ = sorted((rep - nxt) & cur, key=lambda x: gi[x]); i_ = sorted((nxt - rep) - cur, key=lambda x: -gi[x])
        m = min(len(o_), len(i_)); o_, i_ = o_[:m], i_[:m]
        so, si = set(o_), set(i_)
        est = 0.45 * len(si & KT) + 0.1 * len(si & KF) - 0.45 * len(so & KT) - 0.1 * len(so & KF)
        print("%-16s %7.3f %7.3f｜換 %2d：出 %2d/%2d｜進 %2d/%2d｜%+.1f" % (
            n, auc(lab[m_all], g[m_all]), auc(lab[m_bd], g[m_bd]), m, len(so & KT), len(so & KF), len(si & KF), len(si & KT), est))
        out[n] = (g, o_, i_)
    for c in combos:
        g = out[c][0]
        res = {}
        for (k, j), v in zip(keys, g):
            res.setdefault(k, {})[str(j)] = round(float(v), 6)
        json.dump(res, open(os.path.join(HERE, "fork2_combo_%s_scores.json" % c.replace("+", "_")), "w", encoding="utf-8"))
    for c in write:
        g, o_, i_ = out[c]
        S = json.loads(json.dumps(S0))
        reason = collections.Counter(S[k][i].get("reason") for x in cur for k, i in [kj2obj[x]]).most_common(1)[0][0]
        tag = c.replace("+", "_")
        with open(os.path.join(HERE, "fork2_swaps_%s.csv" % tag), "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh); w.writerow(["動作", "影像", "面板序號", "物件序號", "mix名次", "組合分數"] + names)
            for act, L_ in (("換出", o_), ("換進", i_)):
                for x in L_:
                    k, i = kj2obj[x]; ix = keys.index(x)
                    w.writerow([act, x[0], x[1], i, mrank[ix], round(float(g[ix]), 4)] + [round(float(R[n][ix]), 3) for n in names])
                    if act == "換出":
                        S[k][i] = {"label": "solar_panel", "points": S[k][i]["points"]}
                    else:
                        S[k][i] = {"label": "hotspot", "points": S[k][i]["points"], "reason": reason}
        path = os.path.join(HERE, "fork2_submission_%s.json" % tag)
        json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
        nh = lambda X: sum(o["label"] == "hotspot" for v in X.values() for o in v)
        print("→ %s：換 %d（hotspot 數 %d → %d），SHA-256 %s" % (os.path.basename(path), len(o_), nh(S0), nh(S),
              hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main([x for x in o.get("write", "").split(",") if x])
