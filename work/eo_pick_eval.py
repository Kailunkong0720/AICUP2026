# -*- coding: utf-8 -*-
"""EO 逐張選分割 / OBB 的自動規則（11/19）：在沒看過的場景（G01 + G07，eo_g0107_eval.py dump=）上評估。
OBB 在 EO 排行榜大升（solar +0.00153），但目視有兩種錯：反光線把面板切成「細長條 + 本體」、小面板陣列變碎框。
規則只看框本身（不看 GT）：每張圖的「異常框比例」= 面積 < lo × 中位、> hi × 中位，或長寬比偏離同圖中位太多的框；
OBB 的異常比例比另一邊多 margin 以上 → 那張退回另一邊。
用法：python eo_pick_eval.py [dump=eo_g0107_dump.pkl]
"""
import collections, os, pickle, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
sys.path.insert(0, HERE)
import official_metric as Mt
from shapely.geometry import Polygon


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def stats(polys):
    P = [poly(p) for p in polys]
    P = [g for g in P if g.area > 0]
    A, ar = [], []
    for g in P:
        c = np.array(g.minimum_rotated_rectangle.exterior.coords)[:3]
        a, b = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])
        A.append(g.area); ar.append(max(a, b) / max(min(a, b), 1e-6))
    return np.array(A), np.array(ar)


def feats(polys, ref=None, lo=0.4, hi=2.5, ar_tol=0.5):
    """回傳 (框數, 異常比例)。面積 < lo / > hi 倍參考中位，或長寬比（最小外接矩形長 / 短邊）偏離參考中位的相對差 > ar_tol（細長條）。
    參考 = ref 那組框（另一邊）的中位；沒給就用自己的（11/19：OBB 一半的框是細長條時，自己的中位會被拉偏 → 用另一邊當參考）。"""
    A, ar = stats(polys)
    if len(A) < 3:
        return len(A), 0.0
    RA, Rar = stats(ref) if ref is not None else (A, ar)
    if len(RA) < 3:
        RA, Rar = A, ar
    med, mar = np.median(RA), np.median(Rar)
    bad = (A < lo * med) | (A > hi * med) | (np.abs(ar - mar) / mar > ar_tol)
    return len(A), float(bad.mean())


def spread(polys, W=1920, H=1080, edge=None):
    """框面積的離散程度（11/19 第二版，對稱、不需參考）：log 面積的標準差；正常陣列每片大小接近 → 小；
    有細長條 / 碎片混在完整面板裡 → 大。原本的框碎掉時（例 test_117）也不會把正確的 OBB 判成異常。"""
    if edge is not None:
        # 11/19 第三版：碰影像邊（edge px 內）的框不算 —— 被邊緣截斷的面板本來就比較小（例 9 → 10 片：OBB 多抓一片截斷面板）
        polys = [p for p in polys if min(x for x, _ in p) > edge and min(y for _, y in p) > edge
                 and max(x for x, _ in p) < W - edge and max(y for _, y in p) < H - edge]
    A, _ = stats(polys)
    return float(np.std(np.log(A))) if len(A) >= 3 else 0.0


def score(D, choose):
    acc = collections.defaultdict(lambda: np.zeros(4))
    for i, d in D.items():
        arm = choose(i, d)
        Gp = [Mt.to_poly(g) for g in d["G"]]
        P = [Mt.to_poly(p) for p in d[arm]]
        r, s = Mt.tiou_image(P, Gp)
        for g in (d["tilt"], d["grp"], "all"):
            acc[g] += [r, s, len(Gp), len(P)]
    out = {}
    for g, (r, s, nG, nP) in acc.items():
        R, P = r / max(nG, 1), s / max(nP, 1)
        out[g] = 2 * R * P / max(R + P, 1e-9)
    return out


def main(dump):
    D = pickle.load(open(os.path.join(HERE, dump), "rb"))
    F = {i: {"seg": feats(d["seg"]), "obb": feats(d["obb"], ref=d["seg"])} for i, d in D.items()}

    def img_f1(d, arm):
        Gp = [Mt.to_poly(g) for g in d["G"]]; P = [Mt.to_poly(p) for p in d[arm]]
        r, s = Mt.tiou_image(P, Gp)
        R, Pp = r / max(len(Gp), 1), s / max(len(P), 1)
        return 2 * R * Pp / max(R + Pp, 1e-9)
    gain = {i: img_f1(d, "obb") - img_f1(d, "seg") for i, d in D.items()}
    rows = [("always seg", lambda i, d: "seg"), ("always obb", lambda i, d: "obb"),
            ("oracle", lambda i, d: "obb" if gain[i] >= 0 else "seg")]
    for m in (0.0, 0.02, 0.05, 0.1, 0.2):
        rows.append(("obb unless bad_obb - bad_seg > %.2f" % m,
                     (lambda m: lambda i, d: "seg" if F[i]["obb"][1] - F[i]["seg"][1] > m else "obb")(m)))
    SP = {i: {a: spread(d[a]) for a in ("seg", "obb")} for i, d in D.items()}
    for m in (0.05, 0.1, 0.2, 0.3, 0.5):
        rows.append(("obb unless spread_obb - spread_seg > %.2f" % m,
                     (lambda m: lambda i, d: "seg" if SP[i]["obb"] - SP[i]["seg"] > m else "obb")(m)))
    SE = {i: {a: spread(d[a], edge=3) for a in ("seg", "obb")} for i, d in D.items()}
    for m in (0.05, 0.1, 0.2, 0.3):
        rows.append(("obb unless spreadNE_obb - _seg > %.2f" % m,
                     (lambda m: lambda i, d: "seg" if SE[i]["obb"] - SE[i]["seg"] > m else "obb")(m)))
    for r in (1.1, 1.2, 1.3, 1.5):
        rows.append(("obb unless n_obb > %.1f × n_seg" % r,
                     (lambda r: lambda i, d: "seg" if F[i]["obb"][0] > r * max(F[i]["seg"][0], 1) else "obb")(r)))
    keys = ("tilted", "upright", "G01", "G07", "all")
    print("%-40s " % "" + " ".join("%9s" % k for k in keys) + "  退回分割張數")
    for name, ch in rows:
        s = score(D, ch)
        n = sum(ch(i, d) == "seg" for i, d in D.items())
        print("%-40s " % name + " ".join("%9.4f" % s.get(k, 0) for k in keys) + "  %d" % n)
    # OBB 比分割差最多的圖：特徵長什麼樣
    worst = sorted(gain, key=gain.get)[:12]
    print("OBB 最差 12 張（F1 差、框數 seg/obb、異常比例 seg/obb）：")
    for i in worst:
        print("  %s %+.4f  n %d/%d  bad %.2f/%.2f  %s" % (i, gain[i], F[i]["seg"][0], F[i]["obb"][0], F[i]["seg"][1], F[i]["obb"][1], D[i]["tilt"]))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("dump", "eo_g0107_dump.pkl"))
