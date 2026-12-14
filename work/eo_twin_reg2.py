# -*- coding: utf-8 -*-
"""彩色 IR ↔ 同編號 EO 對齊第二版（11/26）：用主辦方塗黑後的「非黑區域」形狀解決格子歧義。
第一版（eo_twin_reg.py）發現：縮放 s 幾乎固定（中位 2.347），水平位移 tx 穩定（IQR 239–251），
但垂直位移逐張不同（不是同時拍），而且面板一排排重複 → 只用面板中心點會差整排。
做法：IR 影像降到 160×128 取非黑遮罩；對每個候選 (tx, ty)，把 IR 每個像素映到 EO（s·x + t）取 EO 非黑遮罩，
在「EO 範圍內、且離 IR 上下邊緣 ≥ 0.5 片面板高」的區域算 IoU（陣列頭尾、缺片、空隙決定位置）→ 取最大；
再用面板中心點最小平方細修。輸出 work/eo_twin_reg2.json：{IR 影像: {s, tx, ty, iou, iou2, match, n_ir}}（iou2 = 不同格位的次佳）。
EO 必須蓋住 IR 有效區 ≥ 65%；最佳與不同格位次佳的 IoU 差 ≥ 0.03 才算「對齊可信」（conf）。
用法：python eo_twin_reg2.py
"""
import json, os, sys
import numpy as np
from PIL import Image
import eo_twin_reg as R

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
S = 2.347


def nonblack(path, size=None):
    a = Image.open(path).convert("RGB")
    if size:
        a = a.resize(size, Image.BILINEAR)
    return np.asarray(a).astype(np.int32).sum(2) >= 30


def main(base="FINAL_submission_AUTO_OBBT_EOP_FF26.json"):
    F = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    K = json.load(open(os.path.join(HERE, "test_kinds.json")))
    out = {}
    f = 4                                                   # IR 640×512 → 160×128
    yy, xx = np.mgrid[0:128, 0:160]
    Xi = (xx.ravel() + 0.5) * f; Yi = (yy.ravel() + 0.5) * f
    for k in sorted(K):
        if K[k] != "IRcol_dense":
            continue
        ke = k.replace("/IR/", "/EO/")
        mi = nonblack(os.path.join(ROOT, "9_30_test_set", *k.split("/")), (160, 128)).ravel()
        me_ = nonblack(os.path.join(ROOT, "9_30_test_set", *ke.split("/")))
        Pi, Ci, Ai = R.cents(F[k]); Pe, Ce, Ae = R.cents(F.get(ke, []))
        ph = np.median([p.bounds[3] - p.bounds[1] for p in Pi]) if Pi else 60
        keep_y = (Yi > 0.5 * ph) & (Yi < 512 - 0.5 * ph)
        res = []
        for tx in np.arange(200, 300, 3):
            xe = np.round(S * Xi + tx).astype(int)
            okx = (xe >= 0) & (xe < 1920)
            for ty in np.arange(-480, 260, 3):
                ye = np.round(S * Yi + ty).astype(int)
                ok = okx & (ye >= 0) & (ye < 1080) & keep_y
                if ok.sum() < 0.65 * keep_y.sum():          # EO 至少蓋住 IR 有效區 65%（避免重疊太小時 IoU 假高）
                    continue
                e = me_[ye[ok], xe[ok]]; i = mi[ok]
                u = (e | i).sum()
                res.append(((e & i).sum() / max(u, 1), tx, ty))
        res.sort(key=lambda r: -r[0])
        b = res[0]
        pitch = 0.6 * ph * S
        alt = [r for r in res if abs(r[2] - b[2]) > pitch or abs(r[1] - b[1]) > pitch]
        r = dict(conf=bool(b[0] - (alt[0][0] if alt else 0) >= 0.03), iou=round(float(b[0]), 4), iou2=round(float(alt[0][0]), 4) if alt else 0.0, tx0=float(b[1]), ty0=float(b[2]), n_ir=len(Ci))
        if len(Ci) >= 3 and len(Ce) >= 3:
            q = R.refine((0, S, 0, b[1], b[2]), Ci, Ce, np.median(np.sqrt(Ae)))
            if abs(q["tx"] - b[1]) < 20 and abs(q["ty"] - b[2]) < 20 and abs(q["s"] - S) < 0.05:
                r.update(s=q["s"], tx=q["tx"], ty=q["ty"], match=q["match"], resid=q["resid"])
            else:
                r.update(s=S, tx=float(b[1]), ty=float(b[2]), match=None, resid=None)
        else:
            r.update(s=S, tx=float(b[1]), ty=float(b[2]), match=None, resid=None)
        out[k] = r
    json.dump(out, open(os.path.join(HERE, "eo_twin_reg2.json"), "w"), indent=0)
    v = list(out.values())
    iou = np.array([r["iou"] for r in v]); iou2 = np.array([r["iou2"] for r in v])
    ty = np.array([r["ty"] for r in v]); tx = np.array([r["tx"] for r in v])
    print("影像 %d；IoU 中位 %.3f（10%% %.3f）；次佳不同格位 IoU 中位 %.3f；最佳−次佳 < 0.05 的 %d 張" % (
        len(v), np.median(iou), np.percentile(iou, 10), np.median(iou2), ((iou - iou2) < 0.05).sum()))
    print("tx 分位", np.percentile(tx, [10, 50, 90]).round(0), "ty 分位", np.percentile(ty, [10, 50, 90]).round(0))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_AUTO_OBBT_EOP_FF26.json"))
