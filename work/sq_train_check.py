# -*- coding: utf-8 -*-
"""12/1 主線：訓練集灰階 IR 上也有「小方框」嗎？方框和 GT hotspot 的關係（只讀訓練標籤，不碰測試已知集）。
用 sq_marker.find_squares（同參數）+ 同樣的後處理（框內 ≥ 225 → 灰階圖改用「框內比框外一圈亮」與無暗縫），統計：
  hotspot 面板中有方框的比例 vs solar_panel 面板中有方框的比例；每 3 張取 1 張。
用法：python sq_train_check.py [step=3]
"""
import glob, json, os, sys
import numpy as np
import cv2
from sq_marker import find_squares

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def main(step=3):
    fs = sorted(glob.glob(os.path.join(ROOT, "9_16_train_set", "train", "IR", "label", "*.json")))[::step]
    cnt = {"hotspot": [0, 0], "solar_panel": [0, 0]}; raw = {"hotspot": [0, 0], "solar_panel": [0, 0]}; ex = []
    for n, f in enumerate(fs):
        j = json.load(open(f, encoding="utf-8"))
        im = cv2.imdecode(np.fromfile(f.replace(os.sep + "label" + os.sep, os.sep + "image" + os.sep).replace(".json", ".jpg"), np.uint8), 1)
        if im is None:
            continue
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        sq = find_squares(im)
        good = []
        for cx, cy, w, _, sc in sq:
            x0, y0, s = int(round(cx - w / 2)), int(round(cy - w / 2)), int(w)
            win = g[max(y0 - 2, 0):y0 + s + 2, max(x0 - 2, 0):x0 + s + 2]; inner = g[y0 + 2:y0 + s - 2, x0 + 2:x0 + s - 2]
            if inner.size and (win < 20).mean() <= 0.05 and inner.mean() - np.median(win) >= 10:
                good.append((cx, cy, sc))
        for s in j["shapes"]:
            if s["label"] not in cnt:
                continue
            poly = np.asarray(s["points"], np.float32)
            hit = [c for c in good if cv2.pointPolygonTest(poly, (float(c[0]), float(c[1])), False) >= 0]
            hr = [c for c in sq if cv2.pointPolygonTest(poly, (float(c[0]), float(c[1])), False) >= 0]
            cnt[s["label"]][0] += bool(hit); cnt[s["label"]][1] += 1
            raw[s["label"]][0] += bool(hr); raw[s["label"]][1] += 1
            if hit and s["label"] == "hotspot" and len(ex) < 12:
                ex.append((os.path.basename(f), hit[0]))
        if (n + 1) % 50 == 0:
            print("%d 張：篩選 hotspot %d/%d、solar %d/%d；原始 hotspot %d/%d、solar %d/%d" % (n + 1, *cnt["hotspot"], *cnt["solar_panel"], *raw["hotspot"], *raw["solar_panel"]), flush=True)
    print("完成 %d 張：篩選 hotspot %d/%d、solar %d/%d；原始 hotspot %d/%d、solar %d/%d" % (len(fs), *cnt["hotspot"], *cnt["solar_panel"], *raw["hotspot"], *raw["solar_panel"]))
    print("例：", ex)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("step", 3)))
