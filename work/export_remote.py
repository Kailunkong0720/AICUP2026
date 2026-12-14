# -*- coding: utf-8 -*-
"""把 DINOv3 實驗需要的資料打包給遠端 GPU（CONAN，RTX A6000 48 GB）（11/25 晚）。
內容（和本機 dino3_probe.py / lpft_dino3.py / dino3_self.py 用的輸入完全相同）：
  Xg, Xc：訓練面板 hotspot_cls 64×96 三通道輸入（灰階、測試調色盤上色視角），float16；y、ids、grp（場地）、gfold（gray_val 的 fold 0/1/2，-1 = 不在三場地）
  Xt, tkeys：彩色測試面板同款輸入（影像|面板序號，順序 = inp_color.load_crops）
  Xrgb：彩色測試面板 RGB 切圖（外擴 30%，128×128，uint8）
  pos, neg, cfold：dino3_self 的偽標籤（正 = 最終檔彩色 hotspot、負 = 未選且 mix 名次 > 1400）與 5 折
已知集（排行榜反推）不打包 —— 只在本機評估用。
用法：python export_remote.py [out=D:\\AICUP_ext\\remote_bundle\\bundle.npz]
"""
import json, os, sys, zlib
import numpy as np
import hotspot_cls as H
import quad_refine as Q
from train_pdg import CACHE

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main(out):
    H.set_crop(64, 96); H.set_margin(0)
    Xg, y, ids = H.load_dataset()
    c = np.load(CACHE, allow_pickle=False)
    Xc = c["X_color"]
    assert np.array_equal(ids.astype(str), c["ids"].astype(str))
    g = Q.groups(); grp = np.array([g.get(str(i), "?") for i in ids])
    folds = json.load(open(os.path.join(HERE, "folds.json")))
    gfold = np.full(len(ids), -1)
    for k in ("0", "1", "2"):
        gfold[np.isin(ids, folds[k])] = int(k)
    import inp_color, dino3_self
    import syn_eval as SE
    from fs_eval import color_hot
    keys, Xrgb, T = inp_color.load_crops()
    Xt = dino3_self.gray_inputs(keys, T)
    _, d, _, sel, by, _, _ = SE.known()
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_AUTO_OBBT_EOP.json"), encoding="utf-8"))
    cur, _ = color_hot(S, d, sel, by)
    mix = np.array([sel[k][j]["mix"] for k, j in keys])
    order = np.argsort(-mix, kind="stable"); mrank = np.empty(len(mix), int); mrank[order] = np.arange(1, len(mix) + 1)
    pos = np.array([(k, j) in cur for k, j in keys]); neg = ~pos & (mrank > 1400)
    cfold = np.array([zlib.crc32(k.encode()) % 5 for k, _ in keys])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, Xg=Xg.astype(np.float16), Xc=Xc.astype(np.float16), y=y.astype(np.uint8), ids=ids.astype(str), grp=grp,
             gfold=gfold, Xt=Xt.astype(np.float16), tkeys=np.array(["%s|%d" % (k, j) for k, j in keys]), Xrgb=Xrgb,
             pos=pos, neg=neg, cfold=cfold, mrank=mrank)
    print("→ %s（%.2f GB）Xg %s Xt %s 正 %d 負 %d" % (out, os.path.getsize(out) / 1e9, Xg.shape, Xt.shape, pos.sum(), neg.sum()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("out", __import__("ext_path").dev(r"D:\AICUP_ext\remote_bundle\bundle.npz")))
