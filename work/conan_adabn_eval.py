# -*- coding: utf-8 -*-
"""conan-gpu 12/01：比賽技巧離線驗證 ②「測試域 BN 重新估計（AdaBN）+ TTA」用在 PV-HSD YOLO11m（f3 的一個成員）。
來源技巧：領域泛化 / 跨域比賽常用的 AdaBN（Li et al. 2016，arXiv 1603.04779）與 TTA（Kaggle 偵測比賽標配）。
做法：在「訓練 IR 以測試色盤上色」的 1,046 張圖上（= 離線的目標域，不用任何標籤）重新估計所有 BatchNorm 的 running mean / var，
      再推論；TTA = ultralytics augment=True（尺度 1 / 0.83 / 0.67 + 左右翻轉）。面板分數 = 面板內最強偵測信心（同 conan_synth_color_val.py）。
四種設定：plain / tta / adabn / adabn_tta → runs/conan_synth_pvhsd_adabn.csv；
評估：pvhsd 單獨與 f3（dt + pvhsd* + hsa_r0）、f4（+ pvpanel_v2）的 AP 與尾段準度（fork3_tail_eval 的指標；尾段一律以原始 f3 拿掉前 T）。
只評估、不出上傳檔。用法：python conan_adabn_eval.py [score=1] [eval=1]
"""
import csv, os, sys, time
import numpy as np
import cv2
import torch
import conan_synth_color_val as V

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "runs", "conan_synth_pvhsd_adabn.csv")


def panel_scores(r, shapes):
    B = np.column_stack([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()]) if r.boxes is not None and len(r.boxes) else np.zeros((0, 5))
    out = []
    for s in shapes:
        poly = np.asarray(s["points"], np.float32)
        v = [float(b[4]) for b in B if cv2.pointPolygonTest(poly, (float((b[0] + b[2]) / 2), float((b[1] + b[3]) / 2)), False) >= 0]
        out.append(max(v) if v else 0.0)
    return out


def adabn(yolo, imgs):
    from ultralytics.data.augment import LetterBox
    net = yolo.model.cuda(); lb = LetterBox((1024, 1024), auto=False, stride=32)
    bns = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats(); m.momentum = None          # 累積平均
    net.eval()
    for m in bns:
        m.train()
    with torch.no_grad():
        for c in imgs:
            x = lb(image=c)[:, :, ::-1].transpose(2, 0, 1).copy()
            net(torch.from_numpy(x).float().div(255).unsqueeze(0).cuda())
    net.eval(); print("AdaBN：%d 層 BN 以 %d 張重新估計" % (len(bns), len(imgs)), flush=True)


def score():
    from ultralytics import YOLO
    V.check_palette()
    data = [(stem, V.colorized(stem, img), shapes, img) for stem, img, shapes in V.images()]
    print("上色完成 %d 張" % len(data), flush=True)
    cols = {}
    for name in ("plain", "tta", "adabn", "adabn_tta"):
        y = YOLO(V.PVHSD)
        if name.startswith("adabn"):
            adabn(y, [c for _, c, _, _ in data])
        t0 = time.time(); v = []
        for stem, c, shapes, _ in data:
            r = y.predict(source=c, imgsz=1024, conf=0.001, iou=0.7, max_det=500, device=0, augment=name.endswith("tta"), verbose=False)[0]
            v += panel_scores(r, shapes)
        cols[name] = v; print("%s 完成（%.0f s）" % (name, time.time() - t0), flush=True)
    keys = [(stem, i) for stem, _, shapes, _ in data for i in range(len(shapes))]
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["image", "panel"] + list(cols))
        for n, (s, i) in enumerate(keys):
            w.writerow([s, i] + ["%.5f" % cols[c][n] for c in cols])
    print("→ %s" % OUT, flush=True)


def evaluate():
    from mix_scores import pct_rank
    import fork3_tail_eval as FT
    S, y, fold = FT.load(); N = len(y)
    R = list(csv.DictReader(open(OUT, encoding="utf-8")))
    ref = list(csv.DictReader(open(os.path.join(HERE, "runs", "conan_synth_pvhsd.csv"), encoding="utf-8")))
    assert [(r["image"], r["panel"]) for r in R] == [(r["image"], r["panel"]) for r in ref]
    P = {c: np.array([float(r[c]) for r in R]) for c in ("plain", "tta", "adabn", "adabn_tta")}
    print("和原 CPU pvhsd 的相關（plain 應接近 1）：%s" % {c: round(float(np.corrcoef(P[c], S["pvhsd"])[0, 1]), 3) for c in P})
    Rk = {k: pct_rank(v) for k, v in S.items()}
    f3 = (Rk["dt"] + Rk["pvhsd"] + Rk["hsa_r0"]) / 3
    print("%-22s %6s %20s %8s %s" % ("分數", "AP", "fold AP 0/1/2", "尾段均", "T300K20 T300K50 T600K20 T600K50 T1000K20 T1000K50"))
    for c in P:
        pr = pct_rank(P[c])
        for nm, s in (("pvhsd_" + c, P[c]), ("f3_" + c, (Rk["dt"] + pr + Rk["hsa_r0"]) / 3),
                      ("f4_" + c, (Rk["dt"] + pr + Rk["hsa_r0"] + Rk["pvpanel_v2"]) / 4)):
            aps = [FT.ap(y[fold == f], s[fold == f]) for f in (0, 1, 2)]; tl = []
            for T in (300, 600, 1000):
                for K in (20, 50):
                    v = []
                    for f in (0, 1, 2):
                        m = fold == f
                        v.append(FT.tail(y[m], s[m], f3[m], int(round(T * m.sum() / N)), max(5, int(round(K * m.sum() / N)))))
                    tl.append(np.mean(v))
            print("%-22s %6.3f %20s %8.3f %s" % (nm, FT.ap(y, s), " ".join("%.3f" % x for x in aps), np.mean(tl), " ".join("%.3f" % x for x in tl)))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    if o.get("score", "1") == "1":
        score()
    if o.get("eval", "1") == "1":
        evaluate()
