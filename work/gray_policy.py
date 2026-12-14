# -*- coding: utf-8 -*-
"""灰階 IR hotspot 的選擇規則（在 select_color 產生的 sel 檔上改灰階面板的 hot）。

  mode=g20r（目前主版本 0.8675 的做法）：保留 EO 有 crack 的 36 個（ResNet18 原選），其餘 66 個由 field 重選，
                                        再加 field 最高的 20 個 → 共 122 個
  mode=policy：保留 EO 有 crack 的原選（文字類別需要），其餘依 field 由高到低填到 n 個，
               每張圖最多 cap 個（訓練集裡有 hotspot 的圖幾乎都剛好 1 個）
用法：python gray_policy.py <輸入 sel> <輸出 sel> mode=policy field=hot_big8 n=122 cap=1
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def eo_crack_keys(d):
    return {k.replace("/EO/", "/IR/") for k, v in d.items() if "/EO/" in k
            and any(o["label"] == "crack" and o["conf"] >= 0.5 for o in v)}


def apply(d, mode="policy", field="hot_big8", n=122, cap=1, extra=20):
    eo = eo_crack_keys(d)
    pairs = [(k, o) for k, v in d.items() if "/IR/" in k for o in v if "hot" in o and not o.get("color")]
    old = [i for i, (k, o) in enumerate(pairs) if o["hot"] >= 0.8]
    fixed = [i for i in old if pairs[i][0] in eo]
    s = np.array([o[field] for _, o in pairs])
    if mode == "g20r":
        pool = [i for i in np.argsort(-s) if pairs[i][0] not in eo][:len(old) - len(fixed)]
        chosen = set(fixed) | set(pool)
        add = [i for i in np.argsort(-s) if i not in chosen][:extra]
        chosen |= set(add)
    else:
        chosen, per = set(fixed), {}
        for i in fixed:
            per[pairs[i][0]] = per.get(pairs[i][0], 0) + 1
        for i in np.argsort(-s):
            if len(chosen) >= n:
                break
            k = pairs[i][0]
            if i in chosen or per.get(k, 0) >= cap:
                continue
            chosen.add(i)
            per[k] = per.get(k, 0) + 1
    for i, (k, o) in enumerate(pairs):
        o.setdefault("hot_cls_gray", o["hot"])
        o["hot"] = 1.0 if i in chosen else 0.0
    imgs = {}
    for i in chosen:
        imgs[pairs[i][0]] = imgs.get(pairs[i][0], 0) + 1
    hist = np.bincount(list(imgs.values()))
    return len(chosen), len(fixed), len(set(chosen) & set(old)), hist


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    opts = dict(a.split("=", 1) for a in sys.argv[3:])
    d = json.load(open(os.path.join(HERE, src), encoding="utf-8"))
    n, nf, ov, hist = apply(d, opts.get("mode", "policy"), opts.get("field", "hot_big8"), int(opts.get("n", 122)),
                            int(opts.get("cap", 1)), int(opts.get("extra", 20)))
    json.dump(d, open(os.path.join(HERE, out), "w", encoding="utf-8"), ensure_ascii=False)
    print("灰階 hotspot %d 個（保留 EO 有 crack %d 個；和 ResNet18 原選重疊 %d）；每張圖個數分布 %s"
          % (n, nf, ov, {i: int(c) for i, c in enumerate(hist) if c and i}))
