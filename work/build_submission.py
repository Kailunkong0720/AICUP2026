# -*- coding: utf-8 -*-
"""把 test 原始預測套上門檻與根因文字，產生可上傳的 submission.json，並用官方 kit 檢查格式。
用法：python build_submission.py                              （用 thresholds.json）
      python build_submission.py hotspot=0.5 out=submission_B.json （覆寫某類門檻 / 輸出檔名）
      其他參數：preds=<原始預測檔>、reasons=<根因句檔，預設 reasons.json>、hotspot_color=<偽彩色 IR 的 hotspot 門檻>、
                spot_color= / vlm_color=（彩色 IR 改用熱斑分數 / VLM 分數判斷）
      （會略過 hot 欄位以外的 IR 物件，詳見 reclassify_hotspot.py）
assemble() 也給 eval_official.py 用，讓驗證集和測試集走完全相同的後處理。
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KIT = os.path.join(ROOT, "author-kit_1012")   # 官方 evaluation kit（含 test_images.csv）


CRACK_LIGHT_THR = 150   # EO crack 區域平均亮度：訓練集 G01（淺色、表面缺損）209~231，G04/G07（深色、破裂）53~92


def image_path(key):
    split = key.split("/")[0]
    base = "9_16_train_set" if split == "train" else "9_30_test_set"
    return os.path.join(ROOT, base, *key.split("/"))


def region_brightness(key, points, cache={}):
    import cv2
    import numpy as np
    if key not in cache:
        cache.clear()
        cache[key] = cv2.imdecode(np.fromfile(image_path(key), np.uint8), cv2.IMREAD_GRAYSCALE)
    im = cache[key]
    m = np.zeros(im.shape, np.uint8)
    cv2.fillPoly(m, [np.asarray(points, np.int32)], 1)
    return float(im[m > 0].mean()) if m.any() else 0.0


def assemble(raw, thr, reasons):
    """原始預測 -> 提交格式 {key: [{"label","points"[, "reason"]}]}。
    reasons 有 crack_light / crack_dark 時，crack 依區域亮度選句：淺色面板的小缺損（表面缺損類）
    和深色面板整片碎裂（破裂類）是不同的成因類別，各給該類訓練集裡最常見的原句。"""
    sub = {}
    for key, preds in raw.items():
        objs = []
        for p in preds:
            if "hot" in p:
                # 兩階段 hotspot（reclassify_hotspot.py）：類別由分類器機率決定
                # 偽彩色 IR 沒有訓練資料、比較沒把握，可用 hotspot_color 另設門檻
                t = thr.get("hotspot_color", thr["hotspot"]) if p.get("color") else thr["hotspot"]
                # spot_color=X：彩色 IR 改用 spot_score.py 的局部熱斑分數判斷（分數 >= X 為 hotspot）
                # vlm_color=X：彩色 IR 改用 vlm_hotspot.py 的 VLM 分數判斷
                score = p["hot"]
                if p.get("color") and "spot_color" in thr:
                    score, t = p.get("spot", 0), thr["spot_color"]
                if p.get("color") and "vlm_color" in thr:
                    score, t = p.get("vlm", 0), thr["vlm_color"]
                # mix_color=X：彩色 IR 改用分類器 + VLM 的混合排名（mix_scores.py）
                if p.get("color") and "mix_color" in thr:
                    score, t = p.get("mix", 0), thr["mix_color"]
                if score >= t:
                    p = dict(p, label="hotspot")
                elif p["conf"] >= thr["solar_panel"]:
                    p = dict(p, label="solar_panel")
                else:
                    continue
            elif p["conf"] < thr[p["label"]]:
                continue
            objs.append({"label": p["label"], "points": p["points"]})
        sub[key] = objs

    # 根因文字。hotspot 依「同編號 EO 圖有沒有預測到 crack」選句：
    # 訓練集裡 EO 有 crack 時熱點根因幾乎都是「模組板破裂」，沒有時幾乎都是「隱裂 / 電性異常」
    for key, objs in sub.items():
        eo_key = key.replace("/IR/", "/EO/")
        eo_crack = any(o["label"] == "crack" for o in sub.get(eo_key, []))
        for o in objs:
            if o["label"] == "crack":
                if "crack_light" in reasons:
                    light = region_brightness(key, o["points"]) >= CRACK_LIGHT_THR
                    o["reason"] = reasons["crack_light" if light else "crack_dark"]
                else:
                    o["reason"] = reasons["crack"]
            elif o["label"] == "hotspot":
                k = "hotspot_eo_crack" if eo_crack else "hotspot_eo_ok"
                o["reason"] = reasons.get(k, reasons["hotspot"])
    return sub


def main(argv):
    thr = json.load(open(os.path.join(HERE, "thresholds.json")))
    out_name = "submission.json"
    preds_name = "preds_test.json"
    reasons_name = "reasons.json"
    for arg in argv:
        k, v = arg.split("=")
        if k == "out":
            out_name = v
        elif k == "preds":
            preds_name = v
        elif k == "reasons":
            reasons_name = v
        else:
            thr[k] = float(v)
    print("preds:", preds_name, " reasons:", reasons_name, " thresholds:", thr)
    raw = json.load(open(os.path.join(HERE, preds_name), encoding="utf-8"))
    reasons = json.load(open(os.path.join(HERE, reasons_name), encoding="utf-8"))
    sub = assemble(raw, thr, reasons)
    out = os.path.join(ROOT, out_name)
    with open(out, "w", encoding="utf-8") as f:   # UTF-8、不含 BOM（官方 README 3.2 節）
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    print("wrote", out)
    env = dict(os.environ, PYTHONUTF8="1")
    subprocess.run([sys.executable, os.path.join(KIT, "make_submission.py"), "--check", out], env=env)


if __name__ == "__main__":
    main(sys.argv[1:])
