# -*- coding: utf-8 -*-
"""conan-gpu 11/27：把 Codex / 主線訓練的 PV-HSD 局部 hotspot 偵測器（YOLO11m 1024，group 留出最佳 epoch 67）
套到「彩色 IR 測試面板」（只用 CPU；不碰任何標籤）。
PV-HSD 的 8-bit 預覽是 DJI ironbow 色盤，和我們彩色測試圖的色盤接近 → 直接吃彩色圖（不轉灰階）。
每片面板（SE.known() 的彩色面板 = preds_test_selTC_consq_best.json，和 dt_feats 同一組序號）的分數同 eval_aicup_transfer.py：
  max  = 中心落在面板多邊形內的最強偵測信心；top3 = 前 3 強平均；cnt = 信心 ≥ 0.1 的個數（並用 max 打破同分）
輸出 work/conan_pvhsd_{max,top3,cnt}_scores.json
用法：python conan_pvhsd_test_score.py [imgsz=1024]
"""
import json, os, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
from ext_path import ext
WEIGHTS = ext("pvhsd/pvhsd_local_hotspot_yolo11m_1024_group20_aug1.pt",   # 12/10：套件內優先
              __import__("ext_path").dev(r"D:\AICUP_ext\PV-HSD-2025\runs\pvhsd_local_hotspot_yolo11m_1024_group20_aug1\weights\best.pt"))


def main(imgsz):
    import syn_eval as SE
    from ultralytics import YOLO
    C_, d, keys, sel, by, KT, KF = SE.known()
    model = YOLO(WEIGHTS)
    out = {"max": {}, "top3": {}, "cnt": {}}
    t0 = time.time()
    for n, k in enumerate(sorted(by)):
        im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        r = model.predict(source=im, imgsz=imgsz, conf=0.001, iou=0.7, max_det=500, device="cpu", verbose=False)[0]
        B = np.column_stack([r.boxes.xyxy.numpy(), r.boxes.conf.numpy()]) if r.boxes is not None and len(r.boxes) else np.zeros((0, 5))
        cx, cy = (B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2
        for j in by[k]:
            poly = np.asarray(sel[k][j]["points"], np.float32)
            v = sorted((float(c) for x, y, c in zip(cx, cy, B[:, 4]) if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0), reverse=True)
            out["max"].setdefault(k, {})[str(j)] = round(v[0], 5) if v else 0.0
            out["top3"].setdefault(k, {})[str(j)] = round(float(np.mean(v[:3])), 5) if v else 0.0
            out["cnt"].setdefault(k, {})[str(j)] = round(sum(x >= 0.1 for x in v) + (v[0] if v else 0.0), 5)
        if n < 2 or (n + 1) % 25 == 0:
            print("%d/%d %s 偵測 %d（%.0f s）" % (n + 1, len(by), k, len(B), time.time() - t0), flush=True)
    for v in out:
        json.dump(out[v], open(os.path.join(HERE, "conan_pvhsd_%s_scores.json" % v), "w"))
    print("→ work/conan_pvhsd_{max,top3,cnt}_scores.json（%d 張、%d 片，%.0f s）" % (len(by), sum(len(x) for x in out["max"].values()), time.time() - t0), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("imgsz", 1024)))
