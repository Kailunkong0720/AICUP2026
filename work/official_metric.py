# -*- coding: utf-8 -*-
"""依 author-kit_1012/README.md 第 5～8 節實作的官方評分。

  F1_TIoU ：三個類別各自的 soft F1（r(g) = IoU × 交集/GT 面積、s(p) = IoU × (1 − o)、重複框記 0），再平均
  配對    ：同影像、同類別、IoU >= 0.5，依 IoU 由大到小貪婪一對一
  F1_TEXT ：每個配對成功的 GT 的 s = max BERTScore-F1(rescaled) over 該成因類別的參考描述；
            各成因類別平均 m_k，取調和平均 raw；任一類別沒配對或 m_k <= 0 -> 0；F1_TEXT = (raw − 0.3) / 0.4
  score   ：0.7 × F1_TIoU + 0.3 × F1_TEXT

官方的成因類別與參考描述不公開；驗證時用 root_cause_category() 依訓練集 reason 的關鍵字自行分類，
參考描述 = 訓練集中該類別出現過的所有句子（排除驗證集本身的句子，避免直接抄到答案）。

用法（自我檢查）：python official_metric.py selftest
"""
import json, math, os, re, sys
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TRAIN = os.path.join(ROOT, "9_16_train_set", "train")
CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALY = ("hotspot", "crack")


# ---------------------------------------------------------------- 幾何
def to_poly(points):
    """README 3.1：2 點 = 軸對齊矩形；3 點以上依序連線；不合法用 buffer(0) 修復。"""
    if len(points) == 2:
        (x1, y1), (x2, y2) = points
        points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    p = Polygon(points)
    if not p.is_valid:
        p = p.buffer(0)
    return p


def inter_area(a, b):
    if a.area <= 0 or b.area <= 0:
        return 0.0
    return a.intersection(b).area


def iou_from(a, b, inter):
    u = a.area + b.area - inter
    return inter / u if u > 0 else 0.0


# ---------------------------------------------------------------- 定位分數（第 5 節）
def tiou_image(preds, gts):
    """一張影像、一個類別。preds / gts 是 shapely 多邊形的 list（依提交 / 標準答案順序）。
    回傳 (Σ r(g), Σ s(p))，分母由呼叫端累加。"""
    if not preds or not gts:
        return 0.0, 0.0
    I = [[inter_area(p, g) for g in gts] for p in preds]
    # 1. recall：每個 GT 取交集面積最大的預測（同分取較前面的預測）
    r_sum = 0.0
    for j, g in enumerate(gts):
        best_i, best = -1, 0.0
        for i in range(len(preds)):
            if I[i][j] > best:
                best, best_i = I[i][j], i
        if best_i >= 0 and g.area > 0:
            r_sum += iou_from(preds[best_i], g, best) * (best / g.area)
    # 2. precision：每個預測取交集面積最大的 GT
    s, assigned = [], []
    for i, p in enumerate(preds):
        best_j, best = -1, 0.0
        for j in range(len(gts)):
            if I[i][j] > best:
                best, best_j = I[i][j], j
        if best_j < 0:
            s.append(0.0); assigned.append(-1)
            continue
        others = [gts[j] for j in range(len(gts)) if j != best_j and I[i][j] > 0]
        o = 0.0
        if others:
            from shapely.ops import unary_union
            u = unary_union(others)
            o = p.intersection(u).difference(gts[best_j]).area / p.area
        s.append(iou_from(p, gts[best_j], best) * (1 - o))
        assigned.append(best_j)
    # 3. 重複：同一個 GT 只留 s 最高的（同分留較前面）
    keep = {}
    for i, j in enumerate(assigned):
        if j >= 0 and (j not in keep or s[i] > s[keep[j]]):
            keep[j] = i
    s_sum = sum(s[i] for j, i in keep.items())
    return r_sum, s_sum


def f1_tiou(pred, gt, keys=None):
    """pred / gt：{key: [{"label", "points"}...]}。回傳 (F1_TIoU, {類別: F1_c})。"""
    keys = keys if keys is not None else list(gt)
    out = {}
    for c in CLASSES:
        R = S = nG = nP = 0
        for k in keys:
            P = [to_poly(o["points"]) for o in pred.get(k, []) if o["label"] == c]
            G = [to_poly(o["points"]) for o in gt.get(k, []) if o["label"] == c]
            nP += len(P); nG += len(G)
            r, s = tiou_image(P, G)
            R += r; S += s
        if nG == 0 and nP == 0:
            continue
        Rc = R / nG if nG else 0.0
        Pc = S / nP if nP else 0.0
        out[c] = 2 * Rc * Pc / (Rc + Pc) if Rc + Pc > 0 else 0.0
    return (sum(out.values()) / len(out) if out else 0.0), out


# ---------------------------------------------------------------- 配對（第 6 節）
def match(pred, gt, keys=None):
    """回傳 [(key, gt_index, pred_obj), ...]：配對成功的 GT 與對應的預測。"""
    keys = keys if keys is not None else list(gt)
    pairs = []
    for k in keys:
        for c in ANOMALY:
            G = [(j, o) for j, o in enumerate(gt.get(k, [])) if o["label"] == c]
            P = [o for o in pred.get(k, []) if o["label"] == c]
            Gp = [to_poly(o["points"]) for _, o in G]
            Pp = [to_poly(o["points"]) for o in P]
            cand = []
            for gi, g in enumerate(Gp):
                for pi, p in enumerate(Pp):
                    inter = inter_area(g, p)
                    if inter <= 0:
                        continue
                    v = iou_from(g, p, inter)
                    if v >= 0.5:
                        cand.append((-v, gi, pi))
            cand.sort()
            ug, up = set(), set()
            for _, gi, pi in cand:
                if gi in ug or pi in up:
                    continue
                ug.add(gi); up.add(pi)
                pairs.append((k, G[gi][0], P[pi]))
    return pairs


# ---------------------------------------------------------------- 根因文字（第 7 節）
def root_cause_category(label, reason):
    """依訓練集 reason 的關鍵字推測成因類別（官方分法不公開，這是自己的近似）。"""
    r = reason or ""
    if label == "crack":
        if re.search("表面|表層|缺損|缺口|局部碎裂|非污|非附著|非汙", r) and not re.search("導電", r):
            return "crack_surface"
        return "crack_break"
    if re.search("二極體|電池串", r):
        return "hot_diode"
    if re.search("隱裂|電性|微裂|接觸電阻", r):
        return "hot_microcrack"
    return "hot_break"


_SCORER = None


def bertscorer():
    global _SCORER
    if _SCORER is None:
        from bert_score import BERTScorer
        # 與平台相同：bert-base-chinese、第 8 層、中文、內建 baseline rescale、不用 IDF
        _SCORER = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh",
                             rescale_with_baseline=True, device="cuda")
    return _SCORER


_CACHE = {}


def sentence_score(reason, refs):
    """單句分數 s：reason 與每個參考描述的 rescaled F1 取最高；空白為 0。"""
    if not isinstance(reason, str) or not reason.strip():
        return 0.0
    key = (reason.strip(), tuple(refs))
    if key not in _CACHE:
        _, _, F = bertscorer().score([reason.strip()], [list(refs)])
        v = F.item()
        _CACHE[key] = v if math.isfinite(v) else 0.0
    return _CACHE[key]


def text_aggregate(scores_by_cat, cats_present):
    """第 7.5 節：scores_by_cat {類別: [s...]}（只含配對成功的 GT），cats_present = G。"""
    if not cats_present:
        return 0.0, 0.0, {}
    m = {}
    for k in cats_present:
        v = scores_by_cat.get(k, [])
        if not v:
            return 0.0, 0.0, m
        m[k] = sum(v) / len(v)
    if any(x <= 0 for x in m.values()):
        return 0.0, 0.0, m
    raw = len(m) / sum(1 / x for x in m.values())
    return min(max((raw - 0.3) / 0.4, 0.0), 1.0), raw, m


def f1_text(pred, gt, refs, keys=None):
    """gt 的異常物件需要有 'cat' 欄位；refs {類別: [參考描述...]}。"""
    keys = keys if keys is not None else list(gt)
    present = {o["cat"] for k in keys for o in gt.get(k, []) if o["label"] in ANOMALY}
    by = {}
    for k, gi, p in match(pred, gt, keys):
        cat = gt[k][gi]["cat"]
        by.setdefault(cat, []).append(sentence_score(p.get("reason"), refs[cat]))
    return text_aggregate(by, present)


def score(pred, gt, refs, keys=None):
    t, per = f1_tiou(pred, gt, keys)
    x, raw, m = f1_text(pred, gt, refs, keys)
    return {"score": 0.7 * t + 0.3 * x, "F1_TIoU": t, "F1_TEXT": x, "raw": raw,
            "per_class": per, "per_cause": m}


# ---------------------------------------------------------------- 讀訓練標註當 GT
def load_train_gt(ids, mods=("EO", "IR")):
    gt = {}
    for i in ids:
        for mod in mods:
            d = json.load(open(os.path.join(TRAIN, mod, "label", i + ".json"), encoding="utf-8"))
            objs = []
            for s in d["shapes"]:
                o = {"label": s["label"], "points": s["points"]}
                if s["label"] in ANOMALY:
                    o["reason"] = s.get("reason")
                    o["cat"] = root_cause_category(s["label"], s.get("reason"))
                objs.append(o)
            gt["train/%s/image/%s.jpg" % (mod, i)] = objs
    return gt


def build_refs(exclude_ids=()):
    """參考描述：訓練集各成因類別出現過的句子（排除驗證集的圖，避免答案外洩）。"""
    import glob
    ex = set(exclude_ids)
    refs = {}
    for mod in ("EO", "IR"):
        for f in glob.glob(os.path.join(TRAIN, mod, "label", "*.json")):
            if os.path.splitext(os.path.basename(f))[0] in ex:
                continue
            for s in json.load(open(f, encoding="utf-8"))["shapes"]:
                if s["label"] in ANOMALY and s.get("reason"):
                    refs.setdefault(root_cause_category(s["label"], s["reason"]), set()).add(s["reason"].strip())
    return {k: sorted(v) for k, v in refs.items()}


# ---------------------------------------------------------------- 用 README 的小算例自我檢查
def selftest():
    rect = lambda x1, y1, x2, y2: [[x1, y1], [x2, y2]]
    gt = {"img": [{"label": "crack", "points": rect(0, 0, 10, 10)}, {"label": "crack", "points": rect(20, 0, 30, 10)}]}
    pred = {"img": [{"label": "crack", "points": rect(0, 0, 10, 8)},
                    {"label": "crack", "points": rect(0, 0, 10, 5)},
                    {"label": "crack", "points": rect(5, 0, 30, 10)}]}
    _, per = f1_tiou(pred, gt)
    print("README 5 節算例 F1_crack = %.4f（應為 0.4346）" % per["crack"])
    pred["img"].append({"label": "crack", "points": [[0, 0], [1, 1], [2, 2]]})
    _, per = f1_tiou(pred, gt)
    print("加一個無效多邊形      = %.4f（應為 0.364）" % per["crack"])
    x, raw, _ = text_aggregate({"A": [0.8, 0.6, 0.0], "B": [0.7, 0.5]}, {"A", "B"})
    print("README 7.5 節情況一 F1_TEXT = %.4f（應為 0.5625），raw = %.4f（應為 0.525）" % (x, raw))
    print("情況二（B 沒配對）= %.4f（應為 0）" % text_aggregate({"A": [0.8, 0.6, 0.0]}, {"A", "B"})[0])
    print("情況三（m_B<=0） = %.4f（應為 0）" % text_aggregate({"A": [0.8, 0.6, 0.0], "B": [0.1, -0.2]}, {"A", "B"})[0])
    print("情況四（raw<=0.3）= %.4f（應為 0）" % text_aggregate({"A": [0.8, 0.6, 0.0], "B": [0.2, 0.2]}, {"A", "B"})[0])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
