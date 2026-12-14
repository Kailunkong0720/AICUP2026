# -*- coding: utf-8 -*-
"""偽彩色 IR 專用的熱斑分數：找面板內「比局部背景亮很多的小區塊」。

偽彩色測試圖的面板本身有很強的左右漸層（紫 -> 黃），用「整片面板相對亮度」的分類器會被漸層干擾，
真正的白色熱斑反而抓不到。這裡改成：
  1. 面板切圖（亮度）減掉大尺度模糊後的背景 -> 只留下局部突起
  2. 熱斑分數 = 局部突起的最大值 / 面板亮度的穩健標準差
用法：python spot_score.py preds_test_v2_2stage.json
  在每個彩色 IR 面板加上 spot 欄位，輸出 <輸入>_spot.json，並畫出分數最高的面板供檢查。
"""
import json, os, sys
import cv2
import numpy as np
from hotspot_cls import warp_panel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def luminance(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def spot_score(gray, poly):
    crop = warp_panel(gray, poly).astype(np.float32)
    # 去掉邊緣 4px（面板框線、背景）
    crop = crop[4:-4, 4:-4]
    bg = cv2.GaussianBlur(crop, (0, 0), sigmaX=8)
    resid = crop - bg
    mad = np.median(np.abs(resid - np.median(resid))) + 1.0
    # 用前 0.5% 的平均（不是單一最大像素），避免雜訊點
    top = np.sort(resid.ravel())[-max(3, resid.size // 200):].mean()
    return float(top / mad)


def main(path):
    d = json.load(open(os.path.join(HERE, path), encoding="utf-8"))
    for k, objs in d.items():
        if "/IR/" not in k or not objs or not objs[0].get("color"):
            continue
        gray = luminance(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        for o in objs:
            o["spot"] = round(spot_score(gray, o["points"]), 3)
    out = path.replace(".json", "_spot.json")
    json.dump(d, open(os.path.join(HERE, out), "w", encoding="utf-8"), ensure_ascii=False)
    s = np.array([o["spot"] for v in d.values() for o in v if "spot" in o])
    print("wrote %s；彩色面板 %d 片，spot 分數百分位 50/90/97/99：%s"
          % (out, len(s), np.round(np.percentile(s, [50, 90, 97, 99]), 2)))


if __name__ == "__main__":
    main(sys.argv[1])
