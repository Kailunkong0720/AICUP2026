# -*- coding: utf-8 -*-
"""分類器的 TTA：原圖、左右翻轉、上下翻轉、上下左右翻轉四種預測取平均。

ConvNeXt 分類器在 ensemble 裡比重最大（0.5），但每片面板只判斷一次；TTA 幾乎不花時間，通常小幅有效。
用法：
  python cls_tta.py val [cls=of0_cnx]    G02 上比較（單次 vs TTA）
  python cls_tta.py test [cls=all_cnx]   測試集所有 IR 面板加上 hot_cnx_tta（寫回 preds_test_tta.json）
"""
import json, os, sys
import numpy as np
import hotspot_cls as H

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def tta_predict(m, X):
    views = [X, X[:, :, :, ::-1], X[:, :, ::-1, :], X[:, :, ::-1, ::-1]]
    return np.mean([H.predict(m, np.ascontiguousarray(v)) for v in views], 0)


def run_val(name):
    import official_metric as M
    from eval_cls import panels, crops
    from val_mix import select
    d = panels()
    m = H.load_classifier(name)
    X = crops(d, H.crop_of(name))
    gt = M.load_train_gt(json.load(open(os.path.join(HERE, "folds.json")))["0"], ("IR",))
    items = [o for v in d.values() for o in v]
    for tag, s in (("single", H.predict(m, X)), ("tta4", tta_predict(m, X))):
        for o, x in zip(items, s):
            o["_s"] = float(x)
        res = [M.f1_tiou(select(d, "_s", n), gt)[1]["hotspot"] for n in (200, 250, 300)]
        print("%-7s N=200 %.4f  N=250 %.4f  N=300 %.4f" % ((tag,) + tuple(res)), flush=True)


def run_test(name):
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    m = H.load_classifier(name)
    for k, v in d.items():
        if "/IR/" not in k or not v:
            continue
        gray = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        med, std = H.image_stats(gray, [o["points"] for o in v])
        X = np.stack([H.make_input(gray, o["points"], med, std) for o in v])
        for o, x in zip(v, tta_predict(m, X)):
            o["hot_cnx_tta"] = round(float(x), 5)
    json.dump(d, open(os.path.join(HERE, "preds_test_tta.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote hot_cnx_tta")


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "val":
        run_val(opts.get("cls", "of0_cnx"))
    else:
        run_test(opts.get("cls", "all_cnx"))
