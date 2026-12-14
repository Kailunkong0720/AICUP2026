# -*- coding: utf-8 -*-
"""[fork-2] 12/1 複製自 main_det_pipeline.py（主線原檔不動），加 enc=tp：影像先做 fork2_tpyolo.encode（TP-YOLO 輸入編碼）再送偵測器；輸出改 fork2_ 前綴。
原說明：任意外部熱點偵測器接進 f3（main_p2_pipeline.py 的通用版）。參數 weights= tag= imgsz= cls=（只取該類別的框；空 = 全部）。
1. synth：訓練 IR 用測試色盤上色（同 conan_synth_color_val.colorized），P2 偵測器面板內最強信心 → runs/fork2_synth_pvhsd_p2.csv
2. test：彩色測試面板（color_base，不讀已知集）→ work/fork2_pvhsd_p2_max_scores.json；並寫 work/fork2_pvhsd_avg_max_scores.json = ½(rank 原偵測器 + rank P2)
3. eval：上色訓練集三組場地 AUC / AP：f3（dt + 原偵測器 + HSA R0）vs f3p2（dt + P2 + HSA）vs f3avg（dt + 兩偵測器平均 + HSA）
用法：python fork2_det_pipeline.py synth|test|eval|all weights=<best.pt> tag=<名稱> [imgsz=1024] [cls=0] [enc=tp]
"""
import csv, json, os, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RUNS = os.path.join(HERE, "runs")
O = dict(a.split("=", 1) for a in sys.argv[2:])
P2 = O.get("weights", __import__("ext_path").dev(r"D:\AICUP_ext\PV-HSD-2025\runs\pvhsd_local_hotspot_yolo11m_p2_1024_group20_aug1_retry\weights\best.pt"))
TAG = O.get("tag", "p2"); IMGSZ = int(O.get("imgsz", 1024)); CLS = [int(c) for c in O.get("cls", "").split(",") if c != ""]
ENC = O.get("enc", "")          # tp = TP-YOLO 輸入編碼（fork2_tpyolo.encode，統計凍結在 PV-HSD 訓練組）


def panel_max(model, im, polys, device):
    if ENC == "tp":
        import fork2_tpyolo
        im = fork2_tpyolo.encode(im)
    r = model.predict(source=im, imgsz=IMGSZ, conf=0.001, iou=0.7, max_det=500, device=device, verbose=False, classes=CLS or None)[0]
    B = np.column_stack([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()]) if r.boxes is not None and len(r.boxes) else np.zeros((0, 5))
    cx, cy = (B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2
    out = []
    for poly in polys:
        poly = np.asarray(poly, np.float32)
        v = [float(c) for x, y, c in zip(cx, cy, B[:, 4]) if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0]
        out.append(round(max(v), 5) if v else 0.0)
    return out


def synth():
    import conan_synth_color_val as CS
    from ultralytics import YOLO
    model = YOLO(P2); rows = []; t0 = time.time()
    for n, (stem, img, shapes) in enumerate(CS.images()):
        col = CS.colorized(stem, img)
        vals = panel_max(model, col, [s["points"] for s in shapes], 0)
        for j, v in enumerate(vals):
            rows.append({"image": stem, "panel": j, "pvhsd_" + TAG: v})
        if (n + 1) % 100 == 0:
            print("synth %d（%.0f s）" % (n + 1, time.time() - t0), flush=True)
    with open(os.path.join(RUNS, "fork2_synth_pvhsd_%s.csv" % TAG), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("→ runs/fork2_synth_pvhsd_%s.csv（%d 片）" % (TAG, len(rows)), flush=True)


def test():
    import color_base
    from ultralytics import YOLO
    from mix_scores import pct_rank
    d, keys, sel, by = color_base.load()
    model = YOLO(P2); out = {}; t0 = time.time()
    for k in sorted(by):
        im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        for j, v in zip(by[k], panel_max(model, im, [sel[k][j]["points"] for j in by[k]], "cpu")):
            out.setdefault(k, {})[str(j)] = v
    json.dump(out, open(os.path.join(HERE, "fork2_pvhsd_%s_max_scores.json" % TAG), "w"))
    base = json.load(open(os.path.join(HERE, "conan_pvhsd_max_scores.json")))
    a = np.array([base[k][str(j)] for k, j in keys]); b = np.array([out[k][str(j)] for k, j in keys])
    m = 0.5 * (pct_rank(a) + pct_rank(b)); avg = {}
    for (k, j), v in zip(keys, m):
        avg.setdefault(k, {})[str(j)] = round(float(v), 6)
    json.dump(avg, open(os.path.join(HERE, "fork2_pvhsd_avg%s_max_scores.json" % TAG), "w"))
    print("→ work/fork2_pvhsd_%s_max_scores.json、fork2_pvhsd_avg%s_max_scores.json（%%.0f s；兩偵測器等級相關 %%.3f）" % (TAG, TAG) % (
        time.time() - t0, np.corrcoef(pct_rank(a), pct_rank(b))[0, 1]), flush=True)


def evaluate():
    import hotspot_cls as H
    import quad_refine as Q
    from mix_scores import pct_rank
    R = list(csv.DictReader(open(os.path.join(RUNS, "conan_synth_pvhsd.csv"), encoding="utf-8")))
    P = {(r["image"], r["panel"]): float(r["pvhsd_" + TAG]) for r in csv.DictReader(open(os.path.join(RUNS, "fork2_synth_pvhsd_%s.csv" % TAG), encoding="utf-8"))}
    Hs = {(r["image"], r["panel"]): float(r["hsa_r0"]) for r in csv.DictReader(open(os.path.join(RUNS, "conan_synth_hsa.csv"), encoding="utf-8"))}
    img = np.array([r["image"] for r in R]); y = np.array([int(r["label"]) for r in R])
    dt = pct_rank(np.array([float(r["dt"]) for r in R])); pv = pct_rank(np.array([float(r["pvhsd"]) for r in R]))
    p2 = pct_rank(np.array([P[(r["image"], r["panel"])] for r in R])); hs = pct_rank(np.array([Hs[(r["image"], r["panel"])] for r in R]))
    S = {"f3": (dt + pv + hs) / 3, "f3_" + TAG: (dt + p2 + hs) / 3, "f3avg": (dt + (pv + p2) / 2 + hs) / 3, "f4": (dt + pv + p2 + hs) / 4, TAG: p2}
    folds = json.load(open(os.path.join(HERE, "folds.json")))

    def ap(yy, s):
        o = np.argsort(-s); prec = np.cumsum(yy[o]) / np.arange(1, len(o) + 1); return float((prec * yy[o]).sum() / max(yy.sum(), 1))
    for nm, m in [("全部", np.ones(len(y), bool))] + [("fold %s" % k, np.isin(img, folds[k])) for k in ("0", "1", "2")]:
        if y[m].sum():
            print(nm, "  ".join("%s AUC %.3f AP %.3f" % (k, H.auc(y[m], s[m]), ap(y[m], s[m])) for k, s in S.items()), flush=True)


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "all"
    if a in ("synth", "all"):
        synth()
    if a in ("test", "all"):
        test()
    if a in ("eval", "all"):
        evaluate()
