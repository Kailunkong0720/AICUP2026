# -*- coding: utf-8 -*-
"""灰階 hotspot 的多場景驗證（GT 面板切圖，不受 YOLO 影響，只比分類器和選擇規則）。

fold 0 = G02（遠拍密集）、fold 1 = G04（近拍）、fold 2 = G01/G03/G09/G08（G03 有 31 個 hotspot）。
灰階測試圖每張中位數只有 12 片面板，比較像近拍，所以不能只看 G02。
每個設定 = 一組模型（各 fold 用排除該 fold 訓練的模型），分數取平均後算：
  AUC、AP、最佳 F1（全域門檻）、每張圖最多 1 個 / 2 個 hotspot 時的最佳 F1。
用法：python gray_val.py [設定名 ...]     設定定義在 CONFIGS；sweep 的模型命名 of{k}_<tag>_s{seed}
"""
import json, os, sys
import numpy as np
import hotspot_cls as H

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDS = ("0", "1", "2")
# fold 0 已有的模型（其他 fold 用 of{k}_<tag>）
FOLD0 = {"c22_s0": "of0_cnx22k_lr3", "c22_s1": "of0_cnx22k_lr3_s1", "cs_s0": "of0_cnxs_lr3",
         "cs_s1": "of0_cnxs_lr3_s1", "r18": "of0"}
CONFIGS = {
    "R18（目前灰階基準）": ["r18"],
    "BIG4（22k×2 + Small×2）": ["c22_s0", "c22_s1", "cs_s0", "cs_s1"],
    "22k×2": ["c22_s0", "c22_s1"],
    "Small×2": ["cs_s0", "cs_s1"],
}


def model_name(tag, k):
    return FOLD0[tag] if k == "0" and tag in FOLD0 else "of%s_%s" % (k, tag)


def best_f1(y, s):
    o = np.argsort(-s)
    tp = np.cumsum(y[o])
    f1 = 2 * tp / (np.arange(1, len(o) + 1) + y.sum())
    return float(f1.max()), int(f1.argmax() + 1)


def capped(s, img, cap):
    out = s.copy()
    for u in np.unique(img):
        idx = np.where(img == u)[0]
        if len(idx) > cap:
            out[idx[np.argsort(-s[idx])[cap:]]] = -1
    return out


_PRED = {}
_XC = {}


def inputs_for(name, X):
    """模型訓練時的切圖大小 / 外擴不是預設（64×96、不外擴）時，改用對應的切圖。
    10/22 修正：之前一律用預設切圖評分，96×144（sw_hr）與外擴 30%（sw_m30、sw_csm30）模型的驗證結果是錯的。"""
    c, m = H.crop_of(name), H.margin_of(name)
    if c == (64, 96) and not m:
        return X
    if (c, m) not in _XC:
        H.set_crop(*c); H.set_margin(m)
        _XC[(c, m)] = H.load_dataset()[0]
        H.set_crop(64, 96); H.set_margin(0)
    return _XC[(c, m)]


def scores(tags, k, X, mask):
    ps = []
    for t in tags:
        name = model_name(t, k)
        if name not in _PRED:
            if not os.path.exists(os.path.join(HERE, "runs", "hotspot_cls_%s.pt" % name)):
                return None
            _PRED[name] = H.predict(H.load_classifier(name), inputs_for(name, X)[mask])
        ps.append(_PRED[name])
    if os.environ.get("GV_RANK") == "1":
        # 排名平均：各模型先轉成名次再平均（模型輸出過度自信時，機率平均會被極端值主導）
        from mix_scores import pct_rank
        return np.mean([pct_rank(p) for p in ps], 0)
    return np.mean(ps, 0)


_DATA = {}


def evaluate(tags, verbose=True, label=None):
    """tags 這組模型在 fold 0/1/2 的結果；回傳 {fold: dict}, 平均 [F1 全域, 每圖≤1, 每圖≤2]（缺模型回傳 None）。"""
    if not _DATA:
        _DATA["X"], _DATA["y"], _DATA["ids"] = H.load_dataset()
        _DATA["folds"] = json.load(open(os.path.join(HERE, "folds.json")))
    X, y, ids, folds = _DATA["X"], _DATA["y"], _DATA["ids"], _DATA["folds"]
    label = label or "+".join(tags)
    res = {}
    for k in FOLDS:
        mask = np.isin(ids, folds[k])
        if y[mask].sum() == 0:
            continue
        s = scores(tags, k, X, mask)
        if s is None:
            if verbose:
                print("%-26s %-6s （缺模型）" % (label[:26], k))
            return None, None
        yk, img = y[mask], ids[mask]
        o = np.argsort(-s); prec = np.cumsum(yk[o]) / np.arange(1, len(o) + 1)
        ap = float((prec * yk[o]).sum() / yk.sum())
        r = [best_f1(yk, s), best_f1(yk, capped(s, img, 1)), best_f1(yk, capped(s, img, 2))]
        res[k] = dict(auc=H.auc(yk, s), ap=ap, f1=r[0][0], f1_cap1=r[1][0], f1_cap2=r[2][0])
        if verbose:
            print("%-26s %-6s %6.4f %6.4f %8.3f(%4d) %8.3f(%4d) %8.3f(%4d)" % (
                label[:26], k, H.auc(yk, s), ap, r[0][0], r[0][1], r[1][0], r[1][1], r[2][0], r[2][1]), flush=True)
    m = [float(np.mean([res[k][f] for k in res])) for f in ("f1", "f1_cap1", "f1_cap2")]
    if verbose:
        print("%-26s %-6s %6s %6s %13.3f %13.3f %13.3f" % (label[:26], "平均", "", "", m[0], m[1], m[2]), flush=True)
    return res, m


def main(names):
    names = names or list(CONFIGS)
    print("%-26s %-6s %6s %6s %13s %13s %13s" % ("設定", "fold", "AUC", "AP", "F1(全域)", "F1(每圖≤1)", "F1(每圖≤2)"))
    for cname in names:
        evaluate(CONFIGS.get(cname) or cname.split("+"), label=cname)


if __name__ == "__main__":
    main(sys.argv[1:])
