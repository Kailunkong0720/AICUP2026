# -*- coding: utf-8 -*-
"""過夜方法的比較表（11/6）。彩色沒有 GT，所以除了排行榜之外，只能用真實彩色圖上的代理指標：
外框四邊相對黑縫交叉點的離散度（IQR）。塗黑範圍來自標註，灰階 GT 的離散度很小（L 0.025、R 0.267、T 0.198、B 0.514），所以越小代表越貼近標註。
這個指標不受全域平移影響（colqSX 和 colqS 應該相同），只看每片的一致性。先用排行榜已知的幾份檢查它和分數的方向是否一致，再替候選排序。
用法：python night_summary.py    → work/night_summary.txt
"""
import json, math, os, sys, glob, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from build_fg_refined_submission import is_color, imread, poly
from edge_snap import order, edge_lines, crossings, SIDE

KNOWN = [("FINAL_submission_regrid_all.json", .8864268), ("FINAL_submission_colqR.json", .8886725), ("FINAL_submission_colqS.json", .8893606), ("FINAL_submission_colqS3.json", .8895088), ("FINAL_submission_colqS3H48.json", .8898780)]
OUT = os.path.join(HERE, "night_summary.txt")


def spread(S, keys, imgs):
    D = collections.defaultdict(list)
    for k in keys:
        mc = imgs[k]
        for o in S[k][::2]:             # 每隔一片，省時間
            Q_ = order(o["points"])
            E, _, _ = edge_lines(mc, Q_)
            for s, (a, b, n) in E.items():
                c = crossings(mc, a, b, n)
                if len(c) >= .7 * 15:
                    D[s].append(-(1.0 if s in "RB" else -1.0) * float(np.median([x[1] for x in c])))
    q = {s: float(np.subtract(*np.percentile(D[s], [75, 25]))) for s in SIDE}
    return q, sum(q.values()), {s: float(np.median(D[s])) for s in SIDE}


def compare(A, B):
    ious, dx, dy, ar, bad, txt = [], [], [], [], 0, 0
    for k, v in B.items():
        txt += sorted(str((o["label"], o.get("reason"))) for o in A[k]) != sorted(str((o["label"], o.get("reason"))) for o in v)
        for o in v:
            bad += not (2 <= len(o["points"]) <= 100 and all(math.isfinite(c) for p in o["points"] for c in p) and poly(o["points"]).area > 0)
        if A[k] != v and len(A[k]) == len(v):
            for a, b in zip(A[k], v):
                p, q = poly(a["points"]), poly(b["points"])
                i = p.intersection(q).area
                ious.append(i / (p.area + q.area - i + 1e-9)); dx.append(q.centroid.x - p.centroid.x); dy.append(q.centroid.y - p.centroid.y); ar.append(q.area / max(p.area, 1e-9))
    return dict(iou=float(np.mean(ious)) if ious else 1.0, dx=float(np.median(dx)) if dx else 0.0, dy=float(np.median(dy)) if dy else 0.0, area=float(np.median(ar)) if ar else 1.0, bad=bad, txt=txt)


def main():
    F = json.load(open(os.path.join(ROOT, "FINAL_submission_colqS3.json"), encoding="utf-8"))
    keys = [k for k in sorted(F) if "/IR/" in k and F[k] and is_color(imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))))]
    imgs = {k: imread(os.path.join(ROOT, "9_30_test_set", *k.split("/"))).max(2).astype(np.float32) for k in keys}
    lines = []

    def say(s):
        print(s, flush=True); lines.append(s)
    say("=== 已知排行榜：離散度合計和分數的方向")
    for f, sc in KNOWN:
        S = json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
        q, t, m = spread(S, keys, imgs)
        say("%-36s LB %.7f ｜ 離散度合計 %.3f（%s）" % (f, sc, t, " ".join("%s %.3f" % (s, q[s]) for s in SIDE)))
    say("=== 候選（和最終檔 FINAL_submission_colqS3.json 比）")
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "submission_TC_colq*.json"))):
        n = os.path.basename(p)
        if n in ("submission_TC_colqR.json", "submission_TC_colqS.json", "submission_TC_colqS3.json", "submission_TC_colq.json", "submission_TC_colqSX.json", "submission_TC_colqR_eo.json", "submission_TC_colqEF.json", "submission_TC_colqP.json"):
            continue
        B = json.load(open(p, encoding="utf-8"))
        c = compare(F, B); q, t, m = spread(B, keys, imgs)
        rows.append((t, n, c, q))
    for t, n, c, q in sorted(rows, key=lambda r: r[0]):
        say("%-32s 離散度 %.3f（%s）｜和最終檔 IoU %.4f、位移 %+.3f %+.3f、面積比 %.4f｜格式問題 %d、類別文字不同 %d 張" % (n, t, " ".join("%s %.3f" % (s, q[s]) for s in SIDE), c["iou"], c["dx"], c["dy"], c["area"], c["bad"], c["txt"]))
    open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
