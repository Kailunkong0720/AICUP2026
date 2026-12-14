# -*- coding: utf-8 -*-
"""12/4 主線：DLLP-CNN 第 3 版 —— 加「周圍面板」上下文。
動機：第 1、2 版的裁切把面板外全部塗黑，模型只看到單一面板的顏色；但 hotspot 的定義是「比同一串 / 鄰近面板熱」，
彩色 IR 的色盤是每張圖自己的溫度範圍 → 沒有鄰居當參考，整張偏暖的圖裡普通面板也會被判高（12/4 段 A：CNN .77 → 實測約 15%）。
裁切：面板外框往外擴 0.75 倍寬 / 高（不塗黑），長邊轉直，縮到 128×96；面板固定在中央，模型可比較中央和周圍。
批次 / 損失同第 2 版（dllp_cnn2：舊 56 批 + 12/4 純批次 + 混合批次 Δh 損失）。
mode=val1：只用 12/2 前批次訓練 → 12/3 10 批等級相關（和第 1 版 .745 直接比）
mode=val2：留一段（SEGA / SEGB）預測其 Δh
mode=fit ：全部（seeds 預設 6）→ work/dllp_cnn3_scores.json
用法：python dllp_cnn3.py mode=val1|val2|fit [steps=1500] [seeds=6]
"""
import json, os, sys
import numpy as np
import cv2
import dllp_cnn as DC
import dllp_cnn2 as D2
HERE = os.path.dirname(os.path.abspath(__file__))
H3, W3, MARG = 128, 96, 0.75


def crop_ctx(img, poly):
    p = np.asarray(poly, np.float32); lo, hi = p.min(0), p.max(0); w, h = hi - lo
    x0, y0 = np.floor(lo - MARG * np.array([w, h])).astype(int); x1, y1 = np.ceil(hi + MARG * np.array([w, h])).astype(int)
    H, W = img.shape[:2]
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT); x0 += pad; x1 += pad; y0 += pad; y1 += pad
    c = img[y0:y1, x0:x1]
    if c.shape[0] < c.shape[1]:
        c = np.rot90(c)
    return cv2.resize(np.ascontiguousarray(c), (W3, H3), interpolation=cv2.INTER_AREA)


DC.crop = crop_ctx; DC.H_ = H3; DC.W_ = W3


def main(mode="fit", steps=1500, seeds=6):
    keys, idx, X, bags, mix, inst, unl = D2.load2()
    print("上下文裁切 %s、批次 %d、混合 %d" % (X.shape, len(bags), len(mix)), flush=True)
    if mode == "val1":
        old, new = DC_split(bags)
        pr = np.mean([D2.train2(X, old, [], inst, unl, s, steps) for s in (0, 1, 2)], 0)
        np.save(os.path.join(HERE, "dllp_cnn3_val1.npy"), pr)
        DC.report(keys, pr, old, new, "DLLP-CNN3 上下文（未看 12/3、12/4）")
        return
    if mode == "val2":
        for k in range(len(mix)):
            tr = [m for j, m in enumerate(mix) if j != k]; nm, ia, ir, dh = mix[k]
            pr = np.mean([D2.train2(X, bags, tr, inst, unl, s, steps) for s in (0, 1, 2)], 0)
            print("【留出 %s】第 3 版預測 Δh %+.5f（實測 %+.5f）；加片平均 %.3f、刪片平均 %.3f" % (nm, D2.pred_dh(pr, ia, ir), dh, pr[ia].mean(), pr[ir].mean()), flush=True)
            np.save(os.path.join(HERE, "dllp_cnn3_val_no%s.npy" % nm), pr)
        return
    pr = np.mean([D2.train2(X, bags, mix, inst, unl, s, steps) for s in range(seeds)], 0)
    for nm, ia, ir, dh in mix:
        print("全資料 %s 預測 Δh %+.5f（實測 %+.5f）" % (nm, D2.pred_dh(pr, ia, ir), dh))
    out = {}
    for (k, j), v in zip(keys, pr):
        out.setdefault(k, {})[str(j)] = round(float(v), 6)
    json.dump(out, open(os.path.join(HERE, "dllp_cnn3_scores.json"), "w")); print("→ work/dllp_cnn3_scores.json")


def DC_split(bags):
    """bags = 舊 46 + 12/3 10 + 12/4 純 2（load2 的順序）→ (舊, 12/3)"""
    n_new = len(DC.NEW3)
    return bags[:len(bags) - n_new - len(D2.NEW4)], bags[len(bags) - n_new - len(D2.NEW4):len(bags) - len(D2.NEW4)]


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("mode", "fit"), int(o.get("steps", 1500)), int(o.get("seeds", 6)))
