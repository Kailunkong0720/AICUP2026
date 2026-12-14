# -*- coding: utf-8 -*-
"""逐框找「整區亂掉」的錯誤（11/19；E 修 test_117 的電池格碎片群 solar +0.00041，是 A 的 1.8 倍）。
每個 solar_panel / hotspot 框算三個分數（只讀不改）：
  bg   ：框內黑色背景（亮度 ≤ 12，測試圖模組外塗黑）占比。正確的面板框應該幾乎是 0；高 = 框跨到背景（橫跨兩排、框歪、根本沒有面板）。
  seam ：框內離中線較遠（沿各軸 20～40%、60～80%）的最強接縫分數（seam_calib 同算法，各影像類別的單片 99 百分位做尺度）。
         高 = 框跨過面板縫線（框住 1.5 片、偏移半格）。中點（40～60%）不算：EO 半片模組中間本來就有分隔線。
  frag ：框面積 / 全圖第 75 百分位（碎片群會把中位數拉小，所以用 75 百分位）。
每張圖彙總：可疑框數（bg ≥ 0.2 或 seam ≥ 2 倍門檻）。輸出 box_anomaly.json，依可疑程度排序，給逐張目視用。
用法：python box_anomaly_scan.py [file=FINAL_submission_ABCDE_fix.json]
"""
import collections, json, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from grid_smooth import order

CAL = {"EO": "EO", "IRgray_close": "IRgray", "IRgray_dense": "IRgray", "IRcol_dense": "IRcol"}


def prof(gray, Q, n=64, m=24):
    TL, TR, BR, BL = [np.asarray(p, np.float32) for p in Q]
    t = (np.arange(n) + 0.5) / n
    s = (np.arange(m) + 0.5) / m * 0.8 + 0.1
    A = TL[None, None] + (TR - TL)[None, None] * t[:, None, None] + (BL - TL)[None, None] * s[None, :, None]
    return cv2.remap(gray, A[..., 0].astype(np.float32), A[..., 1].astype(np.float32), cv2.INTER_LINEAR).mean(1)


def off_seam(p):
    """離中線的最強接縫：在 20～40%、60～80% 找峰 / 谷（相對 25～75% 中位、以 10～90% 標準差為尺度）。"""
    n = len(p); ref = np.median(p[n // 4: 3 * n // 4]); sd = p[n // 10: 9 * n // 10].std() + 1e-3
    seg = np.r_[p[int(0.2 * n): int(0.4 * n)], p[int(0.6 * n): int(0.8 * n)]]
    return float(max(seg.max() - ref, ref - seg.min()) / sd)


def main(fn):
    S = json.load(open(os.path.join(ROOT, fn), encoding="utf-8"))
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    cal = json.load(open(os.path.join(HERE, "seam_calib.json")))
    out = []
    for k, objs in sorted(S.items()):
        kd = kinds[k]
        g = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_GRAYSCALE)
        H, W = g.shape; gf = g.astype(np.float32)
        areas = [cv2.contourArea(np.array(o["points"], np.float32)) for o in objs if o["label"] != "crack"]
        if not areas:
            continue
        p75 = float(np.percentile(areas, 75))
        thr = max(cal[CAL[kd]]["thr95"], cal[CAL[kd]]["neg_p99"])
        rows = []
        for i, o in enumerate(objs):
            if o["label"] == "crack":
                continue
            pts = np.array(o["points"], np.float32)
            m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
            n_in = int(m.sum())
            if n_in < 30:
                continue
            bg = float(((g <= 12) & (m > 0)).sum() / n_in)
            sm = 0.0
            if len(pts) == 4:
                Q = order(pts)
                TL, TR, BR, BL = Q
                sm = max(off_seam(prof(gf, Q)), off_seam(prof(gf, np.array([TL, BL, BR, TR]))))
            rows.append(dict(j=i, bg=round(bg, 3), seam=round(sm / thr, 2), frag=round(n_in / p75, 3)))
        sus = [r for r in rows if r["bg"] >= 0.2 or r["seam"] >= 2]
        score = sum(r["bg"] for r in sus) + 0.2 * sum(min(r["seam"], 6) for r in sus)
        out.append(dict(key=k, kind=kd, n=len(rows), n_sus=len(sus), score=round(score, 2), sus=sus))
    out.sort(key=lambda r: -r["score"])
    json.dump(out, open(os.path.join(HERE, "box_anomaly.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    cnt = collections.Counter(r["kind"] for r in out if r["n_sus"])
    print("有可疑框的影像：", dict(cnt))
    for r in out[:30]:
        print("%-13s %s 框 %3d 可疑 %2d 分數 %.2f  例 %s" % (r["kind"], r["key"].split("/")[-1], r["n"], r["n_sus"], r["score"],
                                                    [(s["j"], s["bg"], s["seam"]) for s in r["sus"][:4]]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("file", "FINAL_submission_ABCDE_fix.json"))
