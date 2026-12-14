# -*- coding: utf-8 -*-
"""RGB 調色盤域訓練切圖（11/25 晚，CONAN2 實驗 A 用）。
來源：work/color_val/IR/<id>.jpg（灰階訓練圖用測試調色盤重新上色的 RGB 圖，palette-DG 快取的來源）。
測試彩色圖在面板（模組）以外是塗黑的 → 這裡把「所有標註面板多邊形的聯集（外擴 2 px）」以外塗黑。
切法和測試 Xrgb（inp_color.load_crops）完全相同：minAreaRect 外擴 30%、拉正成 128×128、RGB uint8。
面板順序 = hotspot_cls.load_dataset（同排序、同 shapes 篩選）→ 和 bundle 的 Xg / Xc / y / ids 對齊（有檢查）。
用法：python make_rgb_train.py [out=D:\\AICUP_ext\\remote_bundle\\rgb_train.npz]
"""
import glob, json, os, sys
import cv2
import numpy as np
import hotspot_cls as H
from inp_color import warp_rgb, STORE

HERE = os.path.dirname(os.path.abspath(__file__))


def main(out):
    H.set_crop(64, 96); H.set_margin(0)
    _, y, ids = H.load_dataset()
    X, yy, ii, miss = [], [], [], 0
    for f in sorted(glob.glob(os.path.join(H.SRC, "label", "*.json"))):
        i = os.path.splitext(os.path.basename(f))[0]
        d = json.load(open(f, encoding="utf-8"))
        shapes = [s for s in d["shapes"] if len(s["points"]) >= 3]
        p = os.path.join(HERE, "color_val", "IR", i + ".jpg")
        img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            miss += 1
            img = cv2.imdecode(np.fromfile(os.path.join(H.SRC, "image", i + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        m = np.zeros(img.shape[:2], np.uint8)
        for s in shapes:
            cv2.fillPoly(m, [np.round(np.asarray(s["points"], np.float32)).astype(np.int32)], 1)
        m = cv2.dilate(m, np.ones((5, 5), np.uint8))
        img = img * m[:, :, None]
        for s in shapes:
            X.append(warp_rgb(img, s["points"], STORE)); yy.append(1 if s["label"] == "hotspot" else 0); ii.append(i)
    X = np.stack(X)
    assert np.array_equal(np.array(yy), y) and np.array_equal(np.array(ii), ids.astype(str)), "和 load_dataset 不對齊"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, Xrgb_tr=X)
    print("→ %s %s（缺上色圖 %d 張，用原灰階圖）" % (out, X.shape, miss))
    s = np.concatenate([np.concatenate(list(X[np.where(y == 1)[0][k * 8:(k + 1) * 8]]), 1) for k in range(3)] +
                       [np.concatenate(list(X[np.where(y == 0)[0][k * 8:(k + 1) * 8]]), 1) for k in range(2)], 0)
    cv2.imwrite(os.path.join(os.path.dirname(out), "rgb_train_sample.jpg"), cv2.cvtColor(s, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("out", __import__("ext_path").dev(r"D:\AICUP_ext\remote_bundle\rgb_train.npz")))
