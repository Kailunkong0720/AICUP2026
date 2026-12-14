# -*- coding: utf-8 -*-
"""[fork-2] 12/3 上傳候選的「預測真比例 + 校正 + 區間」（12/02 晚，主線交辦）。只讀既有程式 / 分數檔，不改重現鏈（第 1–52 步）用到的檔。
模型 = fork2_caladd 的選擇偏差權重 MLP（5 seed 平均），標籤 = 37 個已知熱點批次（sup_llp 27 + LLPADD20 / LLPRM15 / ENSRM10 / GT120A15 /
  GTPU80RM10 / GTS90RM10 / GTCXRM10 + CALADD20 .44 / BLOB20 .02 / CALADD40 .05；外框幾何批次 CGF / MVF 與面板標籤無關，不放）。
評估一組面板 S（例如 CONS21 新增的 21 片、RMABS9 改回 solar 的 9 片）：S 的面板與「和 S 有交集的批次」的全部標籤（含 KT / KF / 方框）都不進訓練，
  選擇偏差權重目標 = 最終檔 CALADD20 的未選池 → S 平均預測（out-of-sample）。
校正：參考批次（加片 10 批、刪片 9 批）同樣留一 → 殘差 = 真比例 − 預測；依加 / 刪分開取平均與標準差 → 校正後 = 預測 + 平均殘差，
  區間 = ± 1.96 × sqrt(殘差變異 + 二項變異 p(1−p)/n)。
損益平衡（方法總整理 §2）：加片真比例 ≥ 約 .35 才划算；刪片被刪者真比例 ≤ 約 .37 才划算。
用法：python fork2_f2x.py calib | eval | f2x
"""
import json, os, sys, time
import numpy as np
import fork2_llp_cal as C
import sup_llp as SL
from fs_eval import color_hot

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
B = C.FINAL[:-5]
F20 = B + "_CALADD20.json"
C.EXTRA.extend([("CALADD20", C.FINAL, F20, "add", .44), ("BLOB20", C.FINAL, B + "_BLOB20.json", "add", .02),
                ("CALADD40", F20, B + "_CALADD20_CALADD40.json", "add", .05)])
NAMES = [b[0] for b in SL.BATCHES] + [b[0] for b in C.EXTRA]
REF_ADD = ["CALADD20", "CALADD40", "BLOB20", "LLPADD20", "GT120A15", "SUPADD120", "SUPADD90", "F3OUT20", "V2P20", "HN9"]
REF_RM = ["ENSRM10", "GTPU80RM10", "GTS90RM10", "GTCXRM10", "LLPRM15", "SUPRM37", "HC37", "RM50", "RM80"]
OUT = os.path.join(HERE, "runs", "fork2_f2x_calib.json")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def setup():
    D = C.data()
    import color_base
    d, keys, sel, by = color_base.load()
    S = json.load(open(os.path.join(ROOT, F20), encoding="utf-8")); cur, kj = color_hot(S, d, sel, by)
    D["pool"] = np.array([(x not in cur) and (x in kj) and d[x[0]][x[1]]["conf"] >= 0.65 for x in keys])
    D["cur20"] = cur
    return D


def heldout_pred(idx_S, seeds=range(5)):
    """S（面板 index）與和 S 有交集的批次全部不進訓練 → 全部面板的預測。"""
    D = C.data(); p, w, mem = C.labels(set(NAMES))
    H = set(int(i) for i in idx_S)
    for nm in NAMES:
        if H & set(mem[nm].tolist()):
            H |= set(mem[nm].tolist())
    tr = np.ones(len(p), bool); tr[list(H)] = False
    ww = C.iw_weights(w, (w >= .7) & tr)
    return np.mean([C.fit_predict("mlp", D["X"], p, ww, tr, seed=s) for s in seeds], 0), len(H)


def calib():
    setup(); _, _, mem = C.labels(set(NAMES)); truth = {b[0]: b[4] for b in SL.BATCHES + C.EXTRA}
    res = {}
    for nm in REF_ADD + REF_RM:
        pr, nh = heldout_pred(mem[nm]); res[nm] = (float(pr[mem[nm]].mean()), truth[nm], len(mem[nm]))
        log("  留出 %-10s n %3d 真 %.2f → 預測 %.3f（殘差 %+.3f，一起拿掉 %d）" % (nm, len(mem[nm]), truth[nm], res[nm][0], truth[nm] - res[nm][0], nh))
    json.dump(res, open(OUT, "w"), indent=1)
    for nm, L in (("加片", REF_ADD), ("刪片", REF_RM)):
        r = np.array([res[n][1] - res[n][0] for n in L])
        log("%s %d 批：殘差平均 %+.3f、標準差 %.3f" % (nm, len(L), r.mean(), r.std(ddof=1)))


def summarize(name, pr_S, kind):
    """kind = add / rm；用 calib 的殘差校正與區間。"""
    res = json.load(open(OUT)); L = REF_ADD if kind == "add" else REF_RM
    r = np.array([res[n][1] - res[n][0] for n in L])
    raw = float(np.mean(pr_S)); cor = float(np.clip(raw + r.mean(), 0, 1)); n = len(pr_S)
    half = 1.96 * np.sqrt(r.var(ddof=1) + cor * (1 - cor) / n)
    be = .35 if kind == "add" else .37
    ev = (cor * 0.00055 - (1 - cor) * 0.0003) * n if kind == "add" else (-(cor * 0.0005) + (1 - cor) * 0.0003) * n
    log("%-8s %s %2d 片：預測 %.3f → 校正 %.3f（95%% 區間 %.2f–%.2f）｜損益平衡 %s %.2f｜期望總分 %+.5f" % (
        name, "加" if kind == "add" else "刪", n, raw, cor, max(0, cor - half), min(1, cor + half), "≥" if kind == "add" else "≤", be, ev))
    return raw, cor, ev


def sets_from(tag, kind):
    """CALADD20 → …_<tag>.json 的差（加：新增的 hotspot；刪：改回 solar 的）→ 面板 index。"""
    D = C.data(); import color_base
    d, keys, sel, by = color_base.load()
    a = color_hot(json.load(open(os.path.join(ROOT, F20), encoding="utf-8")), d, sel, by)[0]
    b = color_hot(json.load(open(os.path.join(ROOT, F20.replace(".json", "_%s.json" % tag)), encoding="utf-8")), d, sel, by)[0]
    S = (b - a) if kind == "add" else (a - b); ix = {x: n for n, x in enumerate(keys)}
    return np.array(sorted(ix[x] for x in S))


def evaluate():
    setup()
    for tag, kind in (("CONS21", "add"), ("RMABS9", "rm")):
        idx = sets_from(tag, kind); pr, nh = heldout_pred(idx)
        log("%s：%d 片（留出時一起拿掉 %d 片標籤）" % (tag, len(idx), nh)); summarize(tag, pr[idx], kind)
        np.save(os.path.join(HERE, "runs", "fork2_f2x_%s_pred.npy" % tag), pr)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "eval"
    {"calib": calib, "eval": evaluate}[step]()
