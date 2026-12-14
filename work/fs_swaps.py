# -*- coding: utf-8 -*-
"""few-shot VLM 的彩色換片「實驗檔」（10/28，使用者同意用一次上傳測試）。

目的：測 few-shot VLM（vlm_fewshot.py，Qwen3-VL-4B、8 個測試域範例、3 組平均）在「沒有排行榜證據的面板」上有沒有判斷力。
排行榜反推篩選只能看已知面板，對新判斷者可能有偏差（palette-DG 已知部分 −0.0093、實際 +0.0030）。
規則（建檔前訂好）：
  基礎 = FINAL_submission_fg_strip_or_dense_trk.json（Public 0.8830009），只動彩色 hotspot 標籤，外框不動
  受保護：主版本 mix 前 790 名；可換出：目前選中、名次 > 790；可換進：未選、名次 ≤ 1,400、偵測信心 ≥ 0.65
  排除：所有排行榜反推的已知面板（lf / lt、Codex 整軌平均換進換出、P1 換進換出）—— 換進換出都不碰
  依 vlm_fs 排名：最差的可換出 ↔ 最好的可換進逐對交換，換進者需高出 margin 0.05，最多 K = 20 對
用法：python fs_swaps.py [K=20] [margin=0.05]
"""
import json, os, sys, hashlib
import numpy as np
from pdg_blend import rank01
import screen
import fs_eval as FE

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def hot_direction(d, keys):
    """各彩色面板的亮度（調色盤反推灰階，外框內平均）相對同圖面板的 z 分數；> 0 = 比同圖面板熱。
    an_knn 是不分方向的異常分數，偏冷（紫色）的面板也會很高 → 換進時要求熱方向。"""
    import cv2
    import hotspot_cls as H
    by = {}
    for k, j in keys:
        by.setdefault(k, []).append(j)
    z = {}
    for k, js in by.items():
        g = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        m = []
        for j in js:
            mask = np.zeros(g.shape, np.uint8)
            cv2.fillPoly(mask, [np.asarray(d[k][j]["points"], np.int32)], 1)
            m.append(float(g[mask > 0].mean()) if mask.any() else 0.0)
        m = np.array(m)
        for j, v in zip(js, (m - np.median(m)) / (m.std() + 1e-6)):
            z[(k, j)] = float(v)
    return z


def main(K, margin, field="vlm_fs", hot_only=False):
    """field：vlm_fs = few-shot 分數（side_vlm_fs.json）；其他 = preds_test_tta.json 的欄位（例如 an_knn）。"""
    C = screen._load(); d, keys = C["d"], C["keys"]
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    reasons = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    S = json.load(open(FE.BASE, encoding="utf-8"))
    by = {}
    for k, j in keys:
        by.setdefault(k, []).append(j)
    cur, kj2obj = FE.color_hot(S, d, sel, by)
    known = set(C["lf"]) | set(C["lt"])
    for name, path in FE.CODEX.items():
        if field == "vlm_fs" and name == "fs10":       # 重建 fs_other10 時不含它自己的結果
            continue
        X, _ = FE.color_hot(json.load(open(path, encoding="utf-8")), d, sel, by)
        known |= (X - cur) | (cur - X)
    if field == "vlm_fs":
        fs = json.load(open(os.path.join(HERE, "side_vlm_fs.json"), encoding="utf-8"))
        fsv = {(k.rsplit("|", 1)[0], int(k.rsplit("|", 1)[1])): float(np.mean(list(v.values()))) for k, v in fs["values"].items()}
    else:
        fsv = {(k, j): float(d[k][j][field]) for k, j in keys}
    idx = {kj: n for n, kj in enumerate(keys)}
    mix = np.array([sel[k][j]["mix"] for k, j in keys])
    order = np.argsort(-mix, kind="stable"); mrank = np.empty(len(mix), int); mrank[order] = np.arange(1, len(mix) + 1)
    r = rank01(np.array([fsv.get(kj, -1.0) for kj in keys]))
    ok = lambda kj: kj in fsv and kj not in known and kj in kj2obj
    out_c = sorted([kj for kj in cur if mrank[idx[kj]] > 790 and ok(kj)], key=lambda kj: r[idx[kj]])
    in_c = sorted([kj for kj in kj2obj if kj not in cur and mrank[idx[kj]] <= 1400 and d[kj[0]][kj[1]]["conf"] >= 0.65 and ok(kj)],
                  key=lambda kj: -r[idx[kj]])
    if hot_only:
        z = hot_direction(d, keys)
        in_c = [kj for kj in in_c if z.get(kj, 0) > 0]
    swaps = []
    for a, b in zip(out_c, in_c):
        if len(swaps) >= K or r[idx[b]] - r[idx[a]] <= margin:
            break
        swaps.append((a, b))
    print("已知面板 %d 片排除；可換出 %d、可換進 %d → 換 %d 對" % (len(known), len(out_c), len(in_c), len(swaps)))
    for a, b in swaps:
        print("   出 %s j%-3d 主版本第 %4d 名 分數 %.3f   ↔   進 %s j%-3d 主版本第 %4d 名 分數 %.3f" % (
            a[0].split("/")[-1][:-4], a[1], mrank[idx[a]], fsv[a], b[0].split("/")[-1][:-4], b[1], mrank[idx[b]], fsv[b]))
    out = json.loads(json.dumps(S))
    for a, b in swaps:
        k, i = kj2obj[a]; out[k][i]["label"] = "solar_panel"; out[k][i].pop("reason", None)
        k, i = kj2obj[b]; out[k][i]["label"] = "hotspot"; out[k][i]["reason"] = reasons["hotspot_eo_ok"]
    for k in S:                                                  # 格式檢查
        assert len(S[k]) == len(out[k])
        for x, y in zip(S[k], out[k]):
            assert x["points"] == y["points"] and y["label"] in ("solar_panel", "hotspot", "crack")
            if y["label"] in ("hotspot", "crack"):
                assert (y.get("reason") or "").strip()
            else:
                assert not y.get("reason")
    nh = lambda X: sum(1 for v in X.values() for o in v if o["label"] == "hotspot")
    assert nh(out) == nh(S)
    tag = ("fs" if field == "vlm_fs" else field.replace("an_", "")) + ("hot" if hot_only else "")
    name = "submission_TC_%s_other%d.json" % (tag, len(swaps))  # 檔名用實際換片對數
    path = os.path.join(ROOT, name)
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest().upper()
    print("→ %s；hotspot 總數 %d（不變）；SHA-256 %s…%s；格式通過" % (name, nh(out), sha[:8], sha[-4:]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("K", 20)), float(o.get("margin", 0.05)), o.get("field", "vlm_fs"), o.get("hot") == "1")
