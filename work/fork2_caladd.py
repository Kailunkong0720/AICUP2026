# -*- coding: utf-8 -*-
"""[fork-2] CALADD 系列（選擇偏差權重 MLP、批次軟標籤）正式建檔腳本（12/02，主線：重現第 52 步 + 下一批）。
模型（= fork2_llp_cal.py 的 mlp_iw，5 seed 平均）：
  特徵 = pu_marker.features（206 個）→ 每欄全域百分位；標籤 = sup_llp 的 KT .85 / KF .25 / 方框 .9 / 27 批 + 新批次（後面覆蓋前面），其餘 .03（w .05）；
  選擇偏差權重 = mix 名次 5 層 × f3 名次 4 層，標籤面板（w ≥ .7）權重 × (未選池比例 / 標籤比例)，夾 [.2, 5]；
  MLP 206→64→32→1（ReLU、Dropout .2）、AdamW lr 2e-3 wd 1e-3、batch 512、60 輪、軟標籤加權 BCE；seed 0–4（torch.manual_seed）、CPU 執行。
步驟：
  add20  ：重現 CALADD20 —— 標籤 = 27 批 + 7 批（LLPADD20 / LLPRM15 / ENSRM10 / GT120A15 / GTPU80RM10 / GTS90RM10 / GTCXRM10），
           未選池（基準 = …GTPU80RM10）偵測信心 ≥ .65 依分數取前 20（= sup_add_build.py）→ 預期 SHA-256 22C136B5D85E752F83C00D94F6907799B5FF0B129EB800E94A3A18573802E938
  lobo40 ：8 個新批次（CALADD20 .44、BLOB20 .02、LLPADD20 .12、GT120A15 .33、ENSRM10 .75、GTPU80RM10 .40、GTS90RM10 .80、GTCXRM10 .50）批次留一 → 等級相關
  add40  ：標籤再加 CALADD20 / BLOB20，基準 = …CALADD20，未選池排除所有已測批次的面板，取前 20 → …CALADD20_CALADD40.json
用法：python fork2_caladd.py add20 [out=<檔名>]      （out 預設 = 正式檔名；檔名已存在就只比對 SHA、不覆寫）
      python fork2_caladd.py lobo40
      python fork2_caladd.py add40 [out=<檔名>]
"""
import collections, hashlib, json, os, sys, time
import numpy as np
import torch
import fork2_llp_cal as C
import sup_llp as SL
from fs_eval import color_hot

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
B = C.FINAL[:-5]                                             # …GTPU80RM10
F20 = B + "_CALADD20.json"; F40 = B + "_CALADD20_CALADD40.json"
SHA20 = "22C136B5D85E752F83C00D94F6907799B5FF0B129EB800E94A3A18573802E938"
NEW = [("CALADD20", C.FINAL, F20, "add", .44), ("BLOB20", C.FINAL, B + "_BLOB20.json", "add", .02)]
if len(sys.argv) < 2 or sys.argv[1] != "add20":             # 12/2 fork：add20 的標籤名單不含 CALADD20 / BLOB20（labels() 只套用名單內批次），
    C.EXTRA.extend(NEW)                                      # 不登記就不會先讀這兩檔 → 第 52 步在乾淨環境不需要「自己的輸出」先存在；輸出不變
EIGHT = ["CALADD20", "BLOB20", "LLPADD20", "GT120A15", "ENSRM10", "GTPU80RM10", "GTS90RM10", "GTCXRM10"]
# 重現條件：CALADD20 當時是 torch CPU 預設 20 執行緒（本機 20 邏輯核、MKL 2025.3）；執行緒數不同 → 浮點累加順序不同 → 前 20 會變（4 執行緒實測不同）。
# 所以固定 20 執行緒（別台電腦核心較少也照樣開 20 個執行緒）。
torch.set_num_threads(int(os.environ.get("CAL_THREADS", 20)))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest().upper()


def set_pool(base):
    """未選池（基準檔沒選、偵測信心 ≥ .65、對得到物件）＝選擇偏差權重的目標分布。"""
    D = C.data(); d, keys = D["d"], D["keys"]
    import color_base
    _, _, sel, by = color_base.load()
    cur, kj = color_hot(json.load(open(os.path.join(ROOT, base), encoding="utf-8")), d, sel, by)
    D["pool"] = np.array([(x not in cur) and (x in kj) and d[x[0]][x[1]]["conf"] >= 0.65 for x in keys])
    return cur, kj


def model(names, tr=None, seeds=range(5)):
    D = C.data(); p, w, mem = C.labels(set(names))
    tr = np.ones(len(p), bool) if tr is None else tr
    ww = C.iw_weights(w, (w >= .7) & tr)
    return np.mean([C.fit_predict("mlp", D["X"], p, ww, tr, seed=s) for s in seeds], 0), mem


def build(base, out, sc, exclude=()):
    """= sup_add_build.py（未選、對得到物件、偵測信心 ≥ .65 依分數取前 k，理由句 = 基準檔彩色 hotspot 最常見那句）；exclude 的面板不選。"""
    D = C.data(); d, keys = D["d"], D["keys"]
    import color_base
    _, _, sel, by = color_base.load()
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8")); cur, kj = color_hot(S, d, sel, by)
    L = sorted([x for x in keys if x not in cur and x in kj and d[x[0]][x[1]]["conf"] >= 0.65 and x not in exclude], key=lambda x: -sc[x])[:20]
    reason = collections.Counter(S[kk][i].get("reason") for x in cur for kk, i in [kj[x]]).most_common(1)[0][0]
    for x in L:
        kk, i = kj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
    return S, L


def write(S, out):
    path = os.path.join(ROOT, out)
    if os.path.exists(path):
        tmp = path + ".check.tmp"
        json.dump(S, open(tmp, "w", encoding="utf-8"), ensure_ascii=False); h = sha(tmp); os.remove(tmp)
        print("檔名已存在（不覆寫）：重建 SHA %s、現有檔 SHA %s → %s" % (h, sha(path), "相同 ✓" if h == sha(path) else "不同 ✗"))
        return h
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False); h = sha(path)
    print("→ %s（SHA-256 %s）" % (out, h)); return h


def scores_json(pr, fn):
    D = C.data(); out = {}
    for (k, j), v in zip(D["keys"], pr):
        out.setdefault(k, {})[str(j)] = round(float(v), 6)
    json.dump(out, open(os.path.join(HERE, fn), "w"))


def add20(out):
    t0 = time.time(); set_pool(C.FINAL)
    names = [b[0] for b in SL.BATCHES] + [b[0] for b in C.EXTRA if b[0] not in ("CALADD20", "BLOB20")]
    pr, _ = model(names)
    scores_json(pr, "fork2_llpcal_mlp_iw5_scores.json")
    D = C.data(); sc = {x: round(float(v), 6) for x, v in zip(D["keys"], pr)}      # 同 sup_add_build：用存檔的 6 位小數分數排序
    S, L = build(C.FINAL, out, sc)
    h = write(S, out)
    print("CALADD20 重現：%s（預期 %s…）%.0f s" % ("✓ 逐位元相同" if h == SHA20 else "✗ 不同", SHA20[:8], time.time() - t0))


def lobo40():
    from scipy.stats import spearmanr
    set_pool(F20)
    D = C.data(); truth = {b[0]: b[4] for b in C.EXTRA}
    names = [b[0] for b in SL.BATCHES] + [b[0] for b in C.EXTRA]
    _, _, mem = C.labels(set(names))
    res = {}
    for nm in EIGHT:
        H = set(mem[nm].tolist())
        for n2 in names:
            if H & set(mem[n2].tolist()):
                H |= set(mem[n2].tolist())
        tr = np.ones(len(D["keys"]), bool); tr[list(H)] = False
        pr, _ = model(names, tr)
        res[nm] = float(pr[mem[nm]].mean())
        print("  留出 %-10s 真 %.2f → 預測 %.3f（一起拿掉 %d 片）" % (nm, truth[nm], res[nm], len(H)), flush=True)
    t = [truth[n] for n in EIGHT]; v = [res[n] for n in EIGHT]
    print("8 新批 批次留一：等級相關 %+.2f、MAE %.3f" % (spearmanr(t, v).correlation, np.mean(np.abs(np.array(t) - np.array(v)))))
    add = [n for n in EIGHT if truth[n] < 0.5 and n in ("CALADD20", "BLOB20", "LLPADD20", "GT120A15")]
    print("  其中加片 4 批（未選面板）等級相關 %+.2f；刪片 4 批 %+.2f" % (
        spearmanr([truth[n] for n in add], [res[n] for n in add]).correlation,
        spearmanr([truth[n] for n in EIGHT if n not in add], [res[n] for n in EIGHT if n not in add]).correlation))


def add40(out):
    t0 = time.time(); set_pool(F20)
    D = C.data()
    names = [b[0] for b in SL.BATCHES] + [b[0] for b in C.EXTRA]
    pr, mem = model(names)
    scores_json(pr, "fork2_caladd40_scores.json")
    sc = {x: round(float(v), 6) for x, v in zip(D["keys"], pr)}
    tested = {D["keys"][i] for nm in mem for i in mem[nm]}
    S, L = build(F20, out, sc, exclude=tested)
    v = np.array([sc[x] for x in L])
    print("CALADD40：未選池（排除已測批次 %d 片）前 20 預測 %.3f（%.3f–%.3f）" % (len(tested), v.mean(), v.min(), v.max()))
    for nm in ("CALADD20", "BLOB20", "LLPADD20", "SUPADD120", "GT120A15", "F3OUT20", "V2P20"):
        print("  和 %-9s 重疊 %d" % (nm, len(set(L) & {D["keys"][i] for i in mem[nm]})))
    write(S, out); print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    step = sys.argv[1]
    if step == "add20":
        add20(o.get("out", F20))
    elif step == "lobo40":
        lobo40()
    elif step == "add40":
        add40(o.get("out", F40))
