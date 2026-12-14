# -*- coding: utf-8 -*-
"""新 VLM 上線前的檢查：彩色測試面板中「現有 ensemble 最像 hotspot」與「最不像」的各 6 片，
看模型實際生成什麼、下一個 token 的前 5 名、以及 Yes/No 分數是否分得開。
用法：python vlm_probe.py model=glm
"""
import json, os, sys
import numpy as np
import torch
from mix_scores import pct_rank
from vlm_hotspot import VLMScorer, crop_panel, read, image_path

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ("hot_cnx", "vlm_avg", "vlm8_avg", "vlmI_avg3")


def main(model):
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    items = [(k, j) for k, v in d.items() for j, o in enumerate(v) if o.get("color")]
    R = np.mean([pct_rank(np.array([d[k][j][f] for k, j in items])) for f in FIELDS], 0)
    order = np.argsort(-R)
    pick = [items[i] for i in list(order[:6]) + list(order[-6:])]
    imgs = [crop_panel(read(image_path(k)), d[k][j]["points"]) for k, j in pick]
    s = VLMScorer(model=model)
    print("prompt 尾端：", repr(s.text[-80:]))
    tok = s.proc.tokenizer
    print("yes ids", s.yes, [tok.decode([t]) for t in s.yes], "no ids", s.no, [tok.decode([t]) for t in s.no])
    scores = s.score(imgs, bs=4)
    with torch.no_grad():
        for b in range(0, len(imgs), 4):
            inp = s.proc(text=[s.text] * len(imgs[b:b + 4]), images=s.wrap(imgs[b:b + 4]), return_tensors="pt",
                         padding=True, **s.proc_kw).to("cuda")
            lg = s.model(**inp).logits[:, -1].float()
            gen = s.model.generate(**inp, max_new_tokens=8, do_sample=False)
            for r in range(len(gen)):
                top = torch.topk(lg[r].softmax(-1), 5)
                txt = tok.decode(gen[r, inp["input_ids"].shape[1]:])
                i = b + r
                print("%s ens=%.3f  score=%.3f  gen=%r  top5=%s" % (
                    "HOT " if i < 6 else "NORM", R[order[i] if i < 6 else order[len(order) - 12 + i]], scores[i],
                    txt, [(tok.decode([t]), round(p, 3)) for p, t in zip(top.values.tolist(), top.indices.tolist())]))


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[1:])
    main(opts.get("model", "glm"))
