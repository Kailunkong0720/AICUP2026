# -*- coding: utf-8 -*-
"""影像層級的判斷（階層式）：先問 VLM「整張圖有沒有異常發熱的面板」，再用這個機率調整面板分數。

hotspot 集中在某些圖、很多圖完全沒有；先判斷整張圖，可以壓低「乾淨圖」裡的誤報。
面板最終分數 = 面板分數的百分位排名 × (1 - ALPHA + ALPHA × 影像機率的百分位排名)
用法：
  python image_gate.py val       fold 0 上比較（面板分數用 fold 0 的 ConvNeXt；不同 ALPHA）
  python image_gate.py test      彩色測試圖加上 img_p（寫回 preds_test_tta.json，每片面板同一個值）
"""
import json, os, sys
import cv2
import numpy as np
from PIL import Image
from vlm_hotspot import VLMScorer, read, image_path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROMPT_IMG = ("This is a thermal infrared image of a solar panel array (brighter / whiter means hotter). "
              "Does any solar panel in this image contain an abnormal hot spot, i.e. a localized area that is clearly "
              "hotter than the rest of that panel and the other panels? Answer with only Yes or No.")


def image_probs(keys):
    s = VLMScorer(prompt=PROMPT_IMG)
    imgs = []
    for k in keys:
        im = read(image_path(k))
        h, w = im.shape[:2]
        f = 640 / max(h, w)
        im = cv2.resize(im, (int(w * f), int(h * f)))
        imgs.append(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
    return dict(zip(keys, s.score(imgs, bs=4)))


def run_val():
    import official_metric as M
    import hotspot_cls as H
    from eval_cls import panels, crops
    from val_mix import select
    from mix_scores import pct_rank
    d = panels()
    keys = [k for k, v in d.items() if v]
    gt = M.load_train_gt(json.load(open(os.path.join(HERE, "folds.json")))["0"], ("IR",))
    has = {k: any(o["label"] == "hotspot" for o in gt[k]) for k in keys}
    P = image_probs(keys)
    from hotspot_cls import auc
    print("影像層級 AUC（有沒有 hotspot）：%.4f（%d 張，有 hotspot %d 張）"
          % (auc(np.array([has[k] for k in keys]), np.array([P[k] for k in keys])), len(keys), sum(has.values())))
    m = H.load_classifier("of0_cnx")
    X = crops(d, H.crop_of("of0_cnx"))
    items = [(k, o) for k in d for o in d[k]]
    cls = pct_rank(H.predict(m, X))
    img_r = pct_rank(np.array([P.get(k, 0) for k, _ in items]))
    for alpha in (0, 0.25, 0.5, 0.75):
        for (k, o), c, r in zip(items, cls, img_r):
            o["_s"] = float(c * (1 - alpha + alpha * r))
        res = [M.f1_tiou(select(d, "_s", n), gt)[1]["hotspot"] for n in (200, 250, 300)]
        print("ALPHA %.2f  N=200 %.4f  N=250 %.4f  N=300 %.4f" % ((alpha,) + tuple(res)), flush=True)


def run_test():
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    keys = [k for k, v in d.items() if v and v[0].get("color")]
    P = image_probs(keys)
    for k in keys:
        for o in d[k]:
            o["img_p"] = round(float(P[k]), 4)
    json.dump(d, open(os.path.join(HERE, "preds_test_tta.json"), "w", encoding="utf-8"), ensure_ascii=False)
    v = np.array(list(P.values()))
    print("彩色測試圖 %d 張：影像機率 >=0.5 的 %d 張" % (len(v), (v >= 0.5).sum()))


if __name__ == "__main__":
    run_val() if sys.argv[1] == "val" else run_test()
