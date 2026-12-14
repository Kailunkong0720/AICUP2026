# -*- coding: utf-8 -*-
"""把提交檔裡 IR 物件的外框換成 1024 模型的最小外接矩形（類別、根因文字都不變）。

依據 geo_ensemble.py（fold 0 官方 TIoU）：640 外接矩形 0.897、640+1024 平均 0.913、
1024 外接矩形 0.9155（最好）。
每個 IR 物件（solar_panel / hotspot），在同一張圖 1024 模型的面板中找 IoU 最高且 >= 0.5 的，
換成它的外接矩形（不放大）；找不到就保留原本的外框。
用法：python geo_apply.py <輸入提交檔> <輸出提交檔> [run=IR_all_1024] [imgsz=1024]
      （IR_all_1024 的外框快取在 rects_test_1024.json，其他模型快取在 rects_test_<run>.json）
"""
import glob, json, os, subprocess, sys
import cv2
import numpy as np
from geo_ensemble import predict_rects, iou

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(HERE, "rects_test_1024.json")


def rects_1024(run="IR_all_1024", imgsz=1024, cache=CACHE):
    if os.path.exists(cache):
        return {k: [np.array(p) for p in v] for k, v in json.load(open(cache)).items()}
    files = sorted(glob.glob(os.path.join(ROOT, "9_30_test_set", "test", "IR", "image", "*.jpg")))
    kp = [("test/IR/image/" + os.path.basename(f), f) for f in files]
    R = predict_rects(run, imgsz, kp)
    json.dump({k: [p.tolist() for p in v] for k, v in R.items()}, open(cache, "w"))
    return R


def main(src, out, run="IR_all_1024", imgsz=1024, s=1.0):
    # 其他模型（例如新訓練配方）的外框快取在 rects_test_<run>.json
    cache = CACHE if run == "IR_all_1024" else os.path.join(HERE, "rects_test_%s.json" % run)
    R = rects_1024(run, imgsz, cache)
    sub = json.load(open(os.path.join(ROOT, src), encoding="utf-8"))
    hit = keep = 0
    for k, objs in sub.items():
        if "/IR/" not in k:
            continue
        for o in objs:
            p = np.array(o["points"], np.float64)
            cand = [(iou(p, q), q) for q in R.get(k, [])]
            v, q = max(cand, key=lambda t: t[0]) if cand else (0, None)
            if v >= 0.5:
                q = q.mean(0) + (q - q.mean(0)) * s      # s：放大倍數（640 模型的慣例是 1.02）
                o["points"] = [[round(float(x), 1), round(float(y), 1)] for x, y in q]
                hit += 1
            else:
                keep += 1
    json.dump(sub, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
    print("IR 外框換成 1024 外接矩形 %d 個，保留原外框 %d 個" % (hit, keep))
    env = dict(os.environ, PYTHONUTF8="1")
    subprocess.run([sys.executable, os.path.join(ROOT, "author-kit_1012", "make_submission.py"), "--check",
                    os.path.join(ROOT, out)], env=env)


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], opts.get("run", "IR_all_1024"), int(opts.get("imgsz", 1024)),
         float(opts.get("s", 1.0)))
