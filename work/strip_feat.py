# -*- coding: utf-8 -*-
"""旁路二極體導通（String Offline）型 hotspot 的外觀特徵，第二版（10/27）。

背景：灰階近拍測試圖被選為 hotspot 的面板，目視多是「面板 1/3 寬整條亮帶 + 底部接線盒亮點」，
和訓練集 G03 二極體類一模一樣；舊特徵 diode_feat.py（hotspot_cls 64×96 切圖）在這些面板上只有 0.7～1.4。
做法：外框 minAreaRect → 透視轉正成直式 48×80（長邊垂直）；只用第 10%～82% 列（避開上下邊框與底部接線盒），
  欄平均 → 三條縱帶（各 1/3 寬）的平均亮度；
  contrast = (最亮帶 − 其他兩帶平均) / 影像中所有面板亮度的標準差（跨面板可比）
  uni      = 各列中「最亮帶仍是同一條、且高出其他兩帶」的比例（整條亮 → 接近 1；局部亮點 → 低）
  strip    = contrast × uni
用法：python strip_feat.py train      訓練集：二極體類（G03 真正的旁路二極體句）vs 其他 hotspot vs 一般面板
      python strip_feat.py test       測試灰階近拍 hotspot（目前用隱裂句）逐片列出 → side_strip.json
"""
import json, os, sys, glob, csv
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def read_gray(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)


def _ang(v):
    return np.degrees(np.arctan2(v[1], v[0])) % 180


def axis_of(polys):
    """同一張圖完整面板（長寬比 ≥ 1.3）長邊方向的中位數（度，0～180）；被影像邊緣截掉的面板用它決定方向。"""
    a = []
    for p in polys:
        box = cv2.boxPoints(cv2.minAreaRect(np.array(p, np.float32)))
        e = [box[1] - box[0], box[2] - box[1]]
        n = [np.linalg.norm(x) for x in e]
        if max(n) >= 1.3 * min(n):
            a.append(_ang(e[int(np.argmax(n))]))
    if not a:
        return None
    t = np.radians(np.array(a) * 2)                             # 角度加倍做圓形平均（0° 與 180° 同方向）
    return float(np.degrees(np.arctan2(np.sin(t).mean(), np.cos(t).mean())) / 2 % 180)


def upright(gray, pts, W=48, H=80, axis=None):
    rect = cv2.minAreaRect(np.array(pts, np.float32))
    box = cv2.boxPoints(rect)                                   # 4 角
    e01, e12 = np.linalg.norm(box[1] - box[0]), np.linalg.norm(box[2] - box[1])
    if axis is not None:                                        # 長邊 = 和該圖面板長邊方向最接近的邊
        d = lambda v: min(abs(_ang(v) - axis), 180 - abs(_ang(v) - axis))
        roll = d(box[1] - box[0]) < d(box[2] - box[1])
    else:
        roll = e01 > e12
    if roll:                                                    # 讓 box[0]→box[1] 是短邊（水平）
        box = np.roll(box, -1, 0)
    # box[0]→box[1] 短邊對到水平（寬 W）、box[1]→box[2] 長邊對到垂直（高 H）
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(box.astype(np.float32), dst)
    return cv2.warpPerspective(gray, M, (W, H), flags=cv2.INTER_AREA).astype(np.float64)


def feats(gray, pts, scale, axis=None):
    c = upright(gray, pts, axis=axis)
    H, W = c.shape
    body = c[int(0.10 * H):int(0.82 * H)]
    b = np.array_split(np.arange(W), 3)
    rows = np.stack([body[:, x[2:-2]].mean(1) for x in b], 1)  # 各帶去掉邊緣 2 欄
    m = rows.mean(0)
    k = int(np.argmax(m))
    others = np.delete(m, k).mean()
    contrast = (m[k] - others) / (scale + 1e-6)
    margin = rows[:, k] - np.delete(rows, k, 1).max(1)
    uni = float((margin > 0.3 * (m[k] - others)).mean()) if m[k] > others else 0.0
    return float(contrast), uni, float(contrast * uni), k


def image_scale(gray, polys):
    v = [upright(gray, p).mean() for p in polys]
    return float(np.std(v)) if len(v) > 2 else float(np.std(gray[gray > 0]))


def run_train():
    from official_metric import root_cause_category
    from hotspot_cls import auc
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "9_16_train_set", "train", "IR", "label", "*.json"))):
        i = os.path.basename(f)[:-5]
        sh = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        if not any(s["label"] == "hotspot" for s in sh):
            continue
        g = read_gray(os.path.join(ROOT, "9_16_train_set", "train", "IR", "image", i + ".jpg"))
        sc = image_scale(g, [s["points"] for s in sh])
        ax = axis_of([s["points"] for s in sh])
        for s in sh:
            r = (s.get("reason") or "")
            cat = "panel" if s["label"] != "hotspot" else ("diode" if "二極體" in r else root_cause_category("hotspot", r))
            rows.append((grp.get(i), cat) + feats(g, s["points"], sc, ax)[:3])
    cats = np.array([r[1] for r in rows]); F = np.array([r[2:] for r in rows])
    for name, n in (("contrast", 0), ("uni", 1), ("strip", 2)):
        dio = cats == "diode"; oth = (cats != "diode") & (cats != "panel"); pan = cats == "panel"
        print("%-8s 二極體 vs 其他 hotspot AUC %.3f；二極體 vs 一般面板 AUC %.3f" % (
            name, auc(np.r_[np.ones(dio.sum()), np.zeros(oth.sum())], np.r_[F[dio, n], F[oth, n]]),
            auc(np.r_[np.ones(dio.sum()), np.zeros(pan.sum())], np.r_[F[dio, n], F[pan, n]])))
    for c in ("diode", "hot_microcrack", "hot_break", "panel"):
        v = F[cats == c, 2]
        print("  %-15s n=%5d strip 分位數 10/50/90%% = %s；≥ 1.0 比例 %.2f" % (c, len(v), np.round(np.quantile(v, [.1, .5, .9]), 2), (v >= 1.0).mean()))


def run_test():
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_fg_col0.5t_gadq.json"), encoding="utf-8"))
    R = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    out = []
    for k, v in sorted(S.items()):
        if "/IR/" not in k or any(o.get("color") for o in d.get(k, [])):
            continue
        pan = [o for o in v if o["label"] in ("solar_panel", "hotspot")]
        if not any(o["label"] == "hotspot" for o in v):     # 近拍 + 密集都算（text_strip.py 依 groups 決定用哪些）
            continue
        g = read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        sc = image_scale(g, [o["points"] for o in pan])
        ax = axis_of([o["points"] for o in pan])
        allf = [feats(g, o["points"], sc, ax)[2] for o in pan]
        for i, o in enumerate(v):
            if o["label"] == "hotspot":
                f = feats(g, o["points"], sc, ax)
                rank = 1 + sum(x > f[2] for x in allf)
                out.append([k, i, o.get("reason") == R["hotspot_eo_ok"], round(f[0], 3), round(f[1], 3), round(f[2], 3), rank, len(pan)])
    for r in sorted(out, key=lambda r: -r[5]):
        print("%-14s o%-3d %s contrast %.2f uni %.2f strip %.2f（圖內第 %d / %d）" % (
            r[0].split("/")[-1][:-4], r[1], "隱裂句" if r[2] else "破裂句", r[3], r[4], r[5], r[6], r[7]))
    json.dump({"field": "strip", "values": out}, open(os.path.join(HERE, "side_strip.json"), "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    run_train() if sys.argv[1] == "train" else run_test()
