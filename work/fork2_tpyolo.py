# -*- coding: utf-8 -*-
"""[fork-2] TP-YOLO thermal-prior 輸入編碼的 PV-HSD 熱點偵測器（12/01，主線指派；本機 5070 Ti）。
論文：Xing et al., TP-YOLO, Remote Sensing 2026, 18(21), 3789（https://doi.org/10.3390/rs18213789）。
編碼（偽彩 RGB → 3 通道，不需要絕對溫度；統計只用 PV-HSD group_train 影像算，凍結後 val / AICUP 上色訓練集 / 測試集共用）：
  Y  = 亮度（cv2 BGR2GRAY：0.299R + 0.587G + 0.114B，0–255）
  C1 = clip((Y − p2) / (p98 − p2), 0, 1)                p2 / p98 = 訓練組全部像素的 2 / 98 百分位
  C2 = clip(max(0, Y − 3×3 平均(Y)) / q2, 0, 1)          q2 = 訓練組 C2 原值的 99 百分位（3×3 在原解析度 640×512）
  C3 = clip(Sobel 梯度幅值(C1) / q3, 0, 1)               q3 = 訓練組的 99 百分位
  → ×255 存 PNG（無損；通道順序 [C1, C2, C3] 放在 cv2 的 B, G, R 位置，推論時用同一個 encode() 產生同樣的陣列）。
訓練：單因素對照 Codex 基線（work/pvhsd_hotspot_model/run_experiment.py，mAP50 .75872 / mAP50-95 .33005 / recall .71335）：
  同 group 切分（D:\\AICUP_ext\\PV-HSD-2025\\data\\group_train.txt / group_val.txt，sha256(seed:prefix) mod 5）、YOLO11m（yolo11m.yaml + yolo11m-seg.pt 權重）、
  imgsz 1024、batch 8、100 輪、patience 18、seed 27112026、同一組 aug（hsv_v .18、上下左右翻轉、scale .25、translate .05、無 mosaic / mixup）。
用法：python fork2_tpyolo.py stats | prepare | train | all
"""
import json, os, pathlib, sys, time
import numpy as np
import cv2

ROOT = pathlib.Path(__import__("ext_path").dev(r"D:\AICUP_ext\PV-HSD-2025"))
DATA = ROOT / "data"
TP = ROOT / "fork2_tp"
STATS = TP / "tp_stats.json"
WEIGHTS = pathlib.Path(__file__).resolve().parent / "yolo11m-seg.pt"
PROJECT = ROOT / "runs"
RUN_NAME = "fork2_pvhsd_tp_yolo11m_1024_group20_aug1"
SEED = 27112026


def luminance(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)


def raw_channels(img_bgr, p2=None, p98=None):
    Y = luminance(img_bgr)
    c2 = np.maximum(Y - cv2.blur(Y, (3, 3), borderType=cv2.BORDER_REFLECT), 0)
    if p2 is None:
        return Y, c2, None
    c1 = np.clip((Y - p2) / max(p98 - p2, 1e-3), 0, 1)
    gx = cv2.Sobel(c1, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(c1, cv2.CV_32F, 0, 1, ksize=3)
    return c1, c2, np.sqrt(gx * gx + gy * gy)


_ST = None


def encode(img_bgr, st=None):
    """偽彩 BGR uint8 → TP 編碼 uint8（H, W, 3）= [C1, C2, C3]。"""
    global _ST
    if st is None:
        if _ST is None:
            _ST = json.load(open(STATS, encoding="utf-8"))
        st = _ST
    c1, c2, c3 = raw_channels(img_bgr, st["p2"], st["p98"])
    out = np.stack([c1, np.clip(c2 / st["q2"], 0, 1), np.clip(c3 / st["q3"], 0, 1)], -1)
    return np.round(out * 255).astype(np.uint8)


def lists():
    tr = [pathlib.Path(p) for p in (DATA / "group_train.txt").read_text(encoding="utf-8").split()]
    va = [pathlib.Path(p) for p in (DATA / "group_val.txt").read_text(encoding="utf-8").split()]
    return tr, va


def stats():
    tr, _ = lists()
    rng = np.random.default_rng(SEED)
    Ys, C2s = [], []
    for p in tr:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        Y, c2, _ = raw_channels(img)
        idx = rng.choice(Y.size, 4000, replace=False)
        Ys.append(Y.ravel()[idx]); C2s.append(c2.ravel()[idx])
    Ys, C2s = np.concatenate(Ys), np.concatenate(C2s)
    p2, p98 = float(np.percentile(Ys, 2)), float(np.percentile(Ys, 98))
    C3s = []
    for p in tr[::4]:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        _, _, c3 = raw_channels(img, p2, p98)
        C3s.append(c3.ravel()[rng.choice(c3.size, 4000, replace=False)])
    st = {"p2": p2, "p98": p98, "q2": float(np.percentile(C2s, 99)), "q3": float(np.percentile(np.concatenate(C3s), 99)),
          "source": "PV-HSD group_train only (%d images, 4000 px each)" % len(tr), "seed": SEED}
    TP.mkdir(parents=True, exist_ok=True)
    json.dump(st, open(STATS, "w", encoding="utf-8"), indent=1)
    print("stats", st, flush=True)


def prepare():
    tr, va = lists()
    st = json.load(open(STATS, encoding="utf-8"))
    t0 = time.time(); out_lists = {}
    for name, rows in (("train", tr), ("val", va)):
        outs = []
        for p in rows:
            split = p.parents[1].name                          # train / valid（PV-HSD 原資料夾）
            dst = TP / split / "images" / (p.stem + ".png")
            lab = TP / split / "labels" / (p.stem + ".txt")
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True); lab.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dst), encode(cv2.imread(str(p), cv2.IMREAD_COLOR), st))
                lab.write_text((p.parents[1] / "labels" / (p.stem + ".txt")).read_text(encoding="utf-8"), encoding="utf-8")
            outs.append(dst.as_posix())
        out_lists[name] = outs
        (TP / ("tp_group_%s.txt" % name)).write_text("\n".join(outs) + "\n", encoding="utf-8")
    (TP / "tp_group_data.yaml").write_text("path: %s\ntrain: tp_group_train.txt\nval: tp_group_val.txt\nnames:\n  0: hotspot\n" % TP.as_posix(), encoding="utf-8")
    print("prepare：train %d / val %d（%.0f s）→ %s" % (len(out_lists["train"]), len(out_lists["val"]), time.time() - t0, TP), flush=True)


def train():
    from ultralytics import YOLO
    model = YOLO("yolo11m.yaml").load(str(WEIGHTS))
    model.train(
        data=str(TP / "tp_group_data.yaml"), epochs=100, patience=18,
        imgsz=1024, batch=8, device=0, workers=4, seed=SEED,
        deterministic=True, project=str(PROJECT), name=RUN_NAME,
        exist_ok=True, verbose=False, close_mosaic=0,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.18,
        fliplr=0.5, flipud=0.5, degrees=0.0, translate=0.05,
        scale=0.25, mosaic=0.0, mixup=0.0, copy_paste=0.0,
        plots=True,
    )


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("stats", "all"):
        stats()
    if mode in ("prepare", "all"):
        prepare()
    if mode in ("train", "all"):
        train()
