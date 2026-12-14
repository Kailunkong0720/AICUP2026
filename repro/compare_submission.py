# -*- coding: utf-8 -*-
"""比較重建檔和參考檔：SHA 不同時，差多少才算重現成功（11/5）。
換一台電腦（不同 GPU / 只有 CPU / 不同 CPU 指令集）時，神經網路的浮點誤差會讓座標末位不同，SHA 必然不同；
之後依外框判斷的規則步驟也可能在門檻邊緣多補或少補一片 solar_panel，物件順序也可能變，所以用外框重疊配對，不看索引。
判定（全部成立才算 PASS）：
  1. 影像鍵值完全相同
  2. hotspot / crack：每張圖的數量相同、文字相同，而且都配對得到（選片和根因文字完全沒變）
  3. solar_panel：配對不到的（IoU < 0.5，兩邊合計）≤ 0.05%
  4. 把參考檔當標準答案，用官方指標計算重建檔：三類別 F1_TIoU 都 ≥ --min（預設 0.998）
用法：python repro/compare_submission.py 參考檔.json 重建檔.json [--min 0.998]
"""
import collections, json, os, sys, hashlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "work"))
import official_metric as M


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest().upper()


def match(a, b):
    """同類別外框配對（中心最近的 6 個裡 IoU 最大者，一對一）。回傳 [(IoU, 中心距離)]、兩邊配對不到的數量。"""
    P, Q = [M.to_poly(o["points"]) for o in a], [M.to_poly(o["points"]) for o in b]
    if not P or not Q:
        return [], len(P), len(Q)
    C = np.array([[q.centroid.x, q.centroid.y] for q in Q])
    cand = []
    for i, p in enumerate(P):
        d = np.linalg.norm(C - [p.centroid.x, p.centroid.y], axis=1)
        for j in np.argsort(d)[:6]:
            x = p.intersection(Q[j]).area
            u = p.area + Q[j].area - x
            if u > 0 and x / u >= .5:
                cand.append((x / u, i, int(j), float(d[j])))
    used_p, used_q, pairs = set(), set(), []
    for iou, i, j, d in sorted(cand, reverse=True):
        if i not in used_p and j not in used_q:
            used_p.add(i); used_q.add(j); pairs.append((iou, d))
    return pairs, len(P) - len(used_p), len(Q) - len(used_q)


def main(ref, new, thr):
    A, B = json.load(open(ref, encoding="utf-8")), json.load(open(new, encoding="utf-8"))
    print("參考 %s\n  SHA %s\n重建 %s\n  SHA %s" % (ref, sha(ref), new, sha(new)))
    if sha(ref) == sha(new):
        print("結果：逐位元相同 → PASS")
        return 0
    bad = []
    if set(A) != set(B):
        bad.append("影像鍵值不同：少 %d、多 %d" % (len(set(A) - set(B)), len(set(B) - set(A))))
    keys = sorted(set(A) & set(B))
    print("完全相同的影像 %d / %d" % (sum(A[k] == B[k] for k in keys), len(keys)))
    for lab in M.CLASSES:
        pairs, miss_a, miss_b, nA, txt = [], 0, 0, 0, 0
        changed = []
        for k in keys:
            a, b = [o for o in A[k] if o["label"] == lab], [o for o in B[k] if o["label"] == lab]
            nA += len(a)
            if len(a) != len(b):
                changed.append("%s %d→%d" % (k.split("/")[-1], len(a), len(b)))
            txt += collections.Counter(o.get("reason") for o in a) != collections.Counter(o.get("reason") for o in b)
            p, x, y = match(a, b); pairs += p; miss_a += x; miss_b += y
        v = np.array(pairs) if pairs else np.zeros((1, 2))
        print("%-12s %6d 個：配對不到 參考 %d / 重建 %d；文字不同 %d 張；IoU 平均 %.5f、最小 %.3f；中心距離 平均 %.3f、最大 %.2f px；數量不同 %s" % (
            lab, nA, miss_a, miss_b, txt, v[:, 0].mean(), v[:, 0].min(), v[:, 1].mean(), v[:, 1].max(), changed or "無"))
        if lab == "solar_panel":
            if miss_a + miss_b > .0005 * max(nA, 1):
                bad.append("solar_panel 配對不到 %d 個，超過 0.05%%" % (miss_a + miss_b))
        elif miss_a or miss_b or txt or changed:
            bad.append("%s 的選片或文字有變動" % lab)
    f, per = M.f1_tiou(B, A)
    print("以參考檔為標準答案的 F1_TIoU：%.5f %s" % (f, {c: round(x, 5) for c, x in per.items()}))
    if min(per.values()) < thr:
        bad.append("有類別低於門檻 %.3f" % thr)
    print("結果：%s" % ("PASS（有浮點差異，但選片、文字不變，外框幾乎相同）" if not bad else "FAIL：" + "；".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    thr = float(a[a.index("--min") + 1]) if "--min" in a else .998
    sys.exit(main(a[0], a[1], thr))
