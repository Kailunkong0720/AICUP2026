# -*- coding: utf-8 -*-
"""conan-gpu 11/27：PV-HSD 面板（conan_pv_panels.py）→ palette-DG 同款 64×96 三通道輸入（hotspot_cls.make_input；
灰階 = ir_color.normalize_ir(真實 DJI 偽彩色) 再轉灰，和彩色測試面板 Xt 完全同一條前處理）。
輸出 D:\\AICUP_ext\\PV-HSD-2025\\conan_pv_crops.npz：X（float16，N×3×96×64）、y、grp（acquisition ID）、val（是否留出群組）、img（影像序號）
用法：python conan_pv_crops.py
"""
import json, os, time
import numpy as np
import cv2
import hotspot_cls as H
from ir_color import normalize_ir

PV = __import__("ext_path").dev(r"D:\AICUP_ext\PV-HSD-2025")


def main():
    H.set_crop(64, 96); H.set_margin(0)
    d = json.load(open(os.path.join(PV, "conan_panels.json")))
    n = sum(len(v["panels"]) for v in d.values())
    X = np.zeros((n, 3, 96, 64), np.float16); y = np.zeros(n, np.uint8); grp = np.empty(n, object); val = np.zeros(n, bool); img = np.zeros(n, np.int32)
    i = 0; t0 = time.time()
    for m, (k, v) in enumerate(sorted(d.items())):
        if not v["panels"]:
            continue
        im = cv2.imdecode(np.fromfile(os.path.join(PV, k), np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(normalize_ir(im), cv2.COLOR_BGR2GRAY)
        polys = [q["points"] for q in v["panels"]]
        med, std = H.image_stats(gray, polys)
        for q in v["panels"]:
            X[i] = H.make_input(gray, q["points"], med, std); y[i] = q["label"]; grp[i] = v["group"]; val[i] = v["val"]; img[i] = m; i += 1
        if (m + 1) % 1000 == 0:
            print("%d 張、%d 片（%.0f s）" % (m + 1, i, time.time() - t0), flush=True)
    out = os.path.join(PV, "conan_pv_crops.npz")
    np.savez(out, X=X[:i], y=y[:i], grp=grp[:i].astype(str), val=val[:i], img=img[:i])
    print("→ %s：%d 片（hotspot %d）、%.2f GB、%.0f s" % (out, i, y[:i].sum(), os.path.getsize(out) / 1e9, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
