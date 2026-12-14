# -*- coding: utf-8 -*-
"""[fork-2] Active LLP：把 12/3 的切半刪片量測當新批次，重訓選擇偏差權重 MLP（12/03，主線交辦）。只讀既有檔，不改重現鏈用到的程式 / 分數檔。
模型同 fork2_caladd（mlp_iw：MLP 5 seed、CPU 固定 20 執行緒、選擇偏差權重 mix × f3 分層）；權重目標 = base 檔的未選池。
標籤：sup_llp 27 批 + 7 新批 + CALADD20 .44 / BLOB20 .02 / CALADD40 .05（= 舊版 37 批）＋ 12/3 新量測（後面覆蓋前面）：
  HD2130RM4 刪 .32｜CALBOT10 刪 .14、CALTOP10（CALADD20 其餘 10）.74｜S90BOT15 刪 .53｜M40BOT（SUPADD40 後 10）刪 .26、M40TOP .74｜
  MP40BOT（PU40 後 10）刪 .02、MP40TOP .95｜MSMALL 刪 .39｜MORIG15 刪 .52｜MS60 刪 .77｜HDRM10 刪 .45｜PU80RM11 刪 .64（主線看板的排行榜反推）。
驗證（val）：最新 6 組 CALBOT10（含前半）、M40（前後半）、MP40（前後半）、MSMALL、MORIG15、MS60 —— 每組與交集批次的標籤全拿掉，
  舊版（37 批）vs 新版（+ 12/3 量測）的預測比例；切半組另看「後半 < 前半」的批內排序。
候選（cand）：base = …CALBOT10_M40_MP40_MSMALL.json；(a) 仍約五成真、未切過的批次，依新 MLP（該批留出）名次刪後半；(b) 未選池前 10 加片。
用法：python fork2_active.py val | cand
"""
import collections, hashlib, json, os, sys, time
import numpy as np
import torch
import fork2_llp_cal as C
import sup_llp as SL
from fs_eval import color_hot

torch.set_num_threads(20)
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
G = C.FINAL[:-5]; CAL = G + "_CALADD20"; OVC = CAL + "_OVCXRM10"; HD4 = OVC + "_HD2130RM4"
CB = HD4 + "_CALBOT10"; M40 = CB + "_M40"; MP = M40 + "_MP40"; BASE = MP + "_MSMALL.json"
OLD = [("CALADD20", C.FINAL, CAL + ".json", "add", .44), ("BLOB20", C.FINAL, G + "_BLOB20.json", "add", .02),
       ("CALADD40", CAL + ".json", CAL + "_CALADD40.json", "add", .05)]
NEWF = [("HD2130RM4", OVC + ".json", HD4 + ".json", "rm", .32), ("CALBOT10", HD4 + ".json", CB + ".json", "rm", .14),
        ("S90BOT15", HD4 + ".json", HD4 + "_S90BOT15.json", "rm", .53), ("M40BOT", CB + ".json", M40 + ".json", "rm", .26),
        ("MP40BOT", M40 + ".json", MP + ".json", "rm", .02), ("MSMALL", M40 + ".json", M40 + "_MSMALL.json", "rm", .39),
        ("MORIG15", MP + ".json", MP + "_MORIG15.json", "rm", .52), ("MS60", MP + ".json", MP + "_MS60.json", "rm", .77),
        ("HDRM10", OVC + ".json", OVC + "_HDRM10.json", "rm", .45), ("PU80RM11", OVC + ".json", OVC + "_PU80RM11.json", "rm", .64)]
TOPS = [("CALTOP10", "CALADD20", "CALBOT10", .74), ("M40TOP", "SUPADD40", "M40BOT", .74), ("MP40TOP", "PU40", "MP40BOT", .95)]
C.EXTRA.extend(OLD + NEWF)
OLDN = [b[0] for b in SL.BATCHES] + [b[0] for b in C.EXTRA if b[0] not in [x[0] for x in NEWF]]
NEWN = [b[0] for b in SL.BATCHES] + [b[0] for b in C.EXTRA] + [t[0] for t in TOPS]
VAL = {"CALBOT10": ["CALBOT10", "CALTOP10"], "M40": ["M40BOT", "M40TOP"], "MP40": ["MP40BOT", "MP40TOP"],
       "MSMALL": ["MSMALL"], "MORIG15": ["MORIG15"], "MS60": ["MS60"]}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


_S = {}


def setup(base=BASE):
    D = C.data()
    if "tops" not in _S:
        _, _, mem = C.labels(set())
        ix = {nm: set(mem[nm].tolist()) for nm in mem}
        for nm, parent, bot, p in TOPS:                      # 前半 = 母批 − 被刪後半（加在批次清單最後 → 覆蓋母批標籤）
            S = {D["keys"][i] for i in ix[parent] - ix[bot]}
            D["batches"].append((nm, "add", p, S))
        _S["tops"] = True
    import color_base
    d, keys, sel, by = color_base.load()
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8")); cur, kj = color_hot(S, d, sel, by)
    D["pool"] = np.array([(x not in cur) and (x in kj) and d[x[0]][x[1]]["conf"] >= 0.65 for x in keys])
    _S.update(cur=cur, kj=kj, S=S)
    return D


def heldout(names, H0, seeds=range(5)):
    """names 的標籤，拿掉面板集合 H0 與和它有交集的批次 → 全部面板預測。"""
    D = C.data(); p, w, mem = C.labels(set(names))
    H = set(int(i) for i in H0)
    for nm in names:
        if H & set(mem[nm].tolist()):
            H |= set(mem[nm].tolist())
    tr = np.ones(len(p), bool); tr[list(H)] = False
    ww = C.iw_weights(w, (w >= .7) & tr)
    return np.mean([C.fit_predict("mlp", D["X"], p, ww, tr, seed=s) for s in seeds], 0), mem


def val():
    setup()
    _, _, mem = C.labels(set(NEWN)); truth = {b[2]: None for b in []}
    T = {b[0]: b[4] for b in SL.BATCHES + C.EXTRA}; T.update({t[0]: t[3] for t in TOPS})
    rows = {"old": [], "new": []}
    for g, parts in VAL.items():
        H0 = set().union(*[set(mem[p].tolist()) for p in parts])
        line = "%-8s" % g
        for ver, names in (("old", OLDN), ("new", NEWN)):
            pr, _ = heldout(names, H0)
            vals = [(p, T[p], float(pr[mem[p]].mean())) for p in parts]
            rows[ver] += [(t, v) for _, t, v in vals]
            line += "｜%s " % ver + " ".join("%s 真 %.2f→%.2f" % (p, t, v) for p, t, v in vals)
        log(line)
    from scipy.stats import spearmanr
    for ver in ("old", "new"):
        t = np.array([a for a, b in rows[ver]]); v = np.array([b for a, b in rows[ver]])
        log("%s：9 個子集 MAE %.3f、偏差 %+.3f、等級相關 %+.2f" % (ver, np.abs(t - v).mean(), (v - t).mean(), spearmanr(t, v).correlation))


def save(S, tag):
    out = os.path.join(ROOT, BASE.replace(".json", "_F2%s.json" % tag))
    assert not os.path.exists(out), out
    json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    log("  → %s（SHA-256 %s）" % (os.path.basename(out), hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))


def cand():
    """(a) 未切過、約五成真的批次依新 MLP 名次刪後半；(b) 未選池前 10 加片。批內排序用全資料新 MLP（同批標籤相同 → 批內名次不洩漏）。"""
    D = setup(); keys = D["keys"]; cur, kj, S0 = _S["cur"], _S["kj"], _S["S"]
    t0 = time.time()
    p, w, mem = C.labels(set(NEWN)); tr = np.ones(len(p), bool); ww = C.iw_weights(w, w >= .7)
    full = np.mean([C.fit_predict("mlp", D["X"], p, ww, tr, seed=s) for s in range(5)], 0)
    sc = {}
    for (k, j), v in zip(keys, full):
        sc.setdefault(k, {})[str(j)] = round(float(v), 6)
    json.dump(sc, open(os.path.join(HERE, "fork2_active_mlp_scores.json"), "w"))
    log("新 MLP（%d 批標籤）→ work/fork2_active_mlp_scores.json（%.0f s）" % (len(NEWN), time.time() - t0))
    ch = lambda f: color_hot(json.load(open(os.path.join(ROOT, f), encoding="utf-8")), D["d"], *__import__("color_base").load()[2:])[0]
    H = "submission_AUTO_OBBT_EOP_FF26LI_HDTA%d.json"
    ix = {x: n for n, x in enumerate(keys)}
    extra = {"HDTA31-40": {ix[x] for x in ch(H % 40) - ch(H % 30)}, "HDTA41-60": {ix[x] for x in ch(H % 60) - ch(H % 40)}}
    M = D["M"]
    tested_rm = set().union(*[set(mem[n].tolist()) for n in [b[0] for b in NEWF] + ["GTS90RM10", "ENSRM10", "GTPU80RM10", "GTCXRM10", "LLPRM15"]])
    T = {"CX41-60": .50, "SUPADD90": .51, "HDTA31-40": .5, "HDTA41-60": .5}
    picks = {}
    for nm, prop in T.items():
        members = set(mem[nm].tolist()) if nm in mem else extra[nm]
        live = [i for i in members if keys[i] in cur and keys[i] not in M]        # 仍選、無方框
        k = len(live) // 2
        order = sorted(live, key=lambda i: full[i]); bot, top = order[:k], order[k:]
        hp, _ = heldout(NEWN, members)                                              # 該批留出的預測（看分離度）
        ov = len(set(bot) & tested_rm)
        log("%-9s 批真 %.2f｜仍選無方框 %d → 刪後 %d｜全資料 MLP 後半 %.3f / 前半 %.3f｜留出預測 後半 %.3f / 前半 %.3f｜後半含已測刪片 %d" % (
            nm, prop, len(live), k, full[bot].mean(), full[top].mean(), hp[bot].mean(), hp[top].mean(), ov))
        picks[nm] = bot
    reason = collections.Counter(S0[kk][i].get("reason") for x in cur for kk, i in [kj[x]]).most_common(1)[0][0]

    def rm(tag, idx):
        S = json.loads(json.dumps(S0))
        for i in idx:
            kk, oi = kj[keys[i]]; S[kk][oi] = {"label": "solar_panel", "points": S[kk][oi]["points"]}
        save(S, tag)
    rm("CX4160", picks["CX41-60"]); rm("S90", picks["SUPADD90"]); rm("HD3160", picks["HDTA31-40"] + picks["HDTA41-60"])
    # (b) 未選池前 10 加片（排除所有已測批次的面板）
    tested = set().union(*[set(mem[n].tolist()) for n in NEWN if n in mem])
    pool = [i for i in np.where(D["pool"])[0] if i not in tested]
    add = sorted(pool, key=lambda i: -full[i])[:10]
    hp, _ = heldout(NEWN, set(add))
    log("ADD10：未選池（排除已測 %d 片）前 10 全資料預測 %.3f（%.3f–%.3f）、留出預測 %.3f" % (len(tested), full[add].mean(), full[add].min(), full[add].max(), hp[add].mean()))
    S = json.loads(json.dumps(S0))
    for i in add:
        kk, oi = kj[keys[i]]; S[kk][oi] = {"label": "hotspot", "points": S[kk][oi]["points"], "reason": reason}
    save(S, "ADD10")


if __name__ == "__main__":
    {"val": val, "cand": cand}[sys.argv[1]]()
