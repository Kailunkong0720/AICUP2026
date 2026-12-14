# -*- coding: utf-8 -*-
"""亮帶規則找漏選的二極體型 hotspot（10/28）。
1. 訓練集：所有灰階圖面板依 strip / uni 規則分組 → P(hotspot | 規則)，分場景、分面板數（近拍 < 60、密集 ≥ 60）
2. 測試灰階：符合規則但目前不是 hotspot 的面板（近拍 = Public 看得到；密集 = 只在 Private）
用法：python strip_missed.py [thr=1.0] [uni=0.85]
不寫任何 side 檔（side_strip.json 由 strip_feat.py 產生）。
"""
import json, os, sys, glob, csv, collections
import numpy as np
import strip_feat as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def train(thr, uni):
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    c = collections.Counter()
    for f in sorted(glob.glob(os.path.join(ROOT, "9_16_train_set", "train", "IR", "label", "*.json"))):
        i = os.path.basename(f)[:-5]
        sh = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        g = F.read_gray(os.path.join(ROOT, "9_16_train_set", "train", "IR", "image", i + ".jpg"))
        sc = F.image_scale(g, [s["points"] for s in sh]); ax = F.axis_of([s["points"] for s in sh])
        size = "dense" if len(sh) >= 60 else "close"
        for s in sh:
            _, u, st, _ = F.feats(g, s["points"], sc, ax)
            if st >= thr and u >= uni:
                c[(grp.get(i), size, s["label"])] += 1
    print("訓練集符合規則的面板（場景, 面板數, 標籤）：")
    for k in sorted(c):
        print("  ", k, c[k])
    hot = sum(v for k, v in c.items() if k[2] == "hotspot"); tot = sum(c.values())
    print("  合計 %d 片，其中 hotspot %d（%.0f%%）" % (tot, hot, 100 * hot / max(tot, 1)))


def test(thr, uni):
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_fg_strip.json"), encoding="utf-8"))
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    out = []
    for k, v in sorted(S.items()):
        if "/IR/" not in k or any(o.get("color") for o in d.get(k, [])):
            continue
        pan = [(i, o) for i, o in enumerate(v) if o["label"] in ("solar_panel", "hotspot")]
        g = F.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        sc = F.image_scale(g, [o["points"] for _, o in pan]); ax = F.axis_of([o["points"] for _, o in pan])
        nh = sum(1 for _, o in pan if o["label"] == "hotspot")
        eo = any(o["label"] == "crack" for o in S.get(k.replace("/IR/", "/EO/"), []))
        for i, o in pan:
            c, u, st, _ = F.feats(g, o["points"], sc, ax)
            if st >= thr and u >= uni and o["label"] == "solar_panel":
                out.append(dict(k=k, i=i, strip=round(st, 3), uni=round(u, 3), n=len(pan), nh=nh, eo=eo))
    for size in ("close", "dense"):
        L = [r for r in out if (r["n"] >= 60) == (size == "dense")]
        print("\n測試 %s：符合規則但未選 %d 片（%d 張圖；圖內已有 hotspot 的 %d 片；EO 有 crack 的圖 %d 片）" % (
            size, len(L), len({r["k"] for r in L}), sum(r["nh"] > 0 for r in L), sum(r["eo"] for r in L)))
        for r in sorted(L, key=lambda r: -r["strip"])[:40]:
            print("   %s o%-3d strip %.2f uni %.2f 面板 %d 已選 %d %s" % (r["k"].split("/")[-1][:-4], r["i"], r["strip"], r["uni"], r["n"], r["nh"], "EO-crack" if r["eo"] else ""))
    json.dump(out, open(os.path.join(HERE, "strip_missed.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    thr, uni = float(o.get("thr", 1.0)), float(o.get("uni", 0.85))
    train(thr, uni)
    test(thr, uni)
