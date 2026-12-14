# -*- coding: utf-8 -*-
"""fork（12/01）：提交檔深入稽核（官方 make_submission.py --check 以外的項目，只讀不改）。
檢查：
  1. 讀取層：BOM、重複 key（object_pairs_hook）、NaN / Infinity 字樣、檔案大小
  2. 和 author-kit_1012/test_images.csv 逐張核對（缺 / 多）
  3. 每個物件：label、points 點數 2～100、座標為有限數值、|座標| ≤ 1e6、reason（hotspot / crack 必須是非空中文字串、≤ 500 字、
     出現在 reasons_TC.json 的句子之一或已知的旁路二極體句）
  4. 幾何：座標超出影像範圍（實際讀影像尺寸）、shapely 無效 / 面積 0、同一張圖完全重複的框、IoU > 0.9 的重疊框
  5. 和參考檔（ref=，例如前一版最終檔）比較：外框是否不變、標籤變更數（依類別 / 影像種類）、reason 變更
用法：python fork_audit.py sub=<提交檔> [ref=<參考檔>]
"""
import collections, hashlib, json, math, os, sys
import cv2
import numpy as np
from shapely.geometry import Polygon, box as sbox

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DIODE = "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。"


def poly(pts):
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        return sbox(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    g = Polygon(pts)
    return g if g.is_valid else g.buffer(0)


def main(sub, ref=None):
    path = os.path.join(ROOT, sub)
    raw = open(path, "rb").read()
    print("檔案 %s：%d bytes（上限 52,428,800）SHA-256 %s" % (sub, len(raw), hashlib.sha256(raw).hexdigest().upper()))
    print("BOM：%s" % ("有 ❌" if raw[:3] == b"\xef\xbb\xbf" else "無 ✓"))
    txt = raw.decode("utf-8")
    bad_tok = [t for t in ("NaN", "Infinity") if t in txt.replace('"NaN"', "")]
    print("NaN / Infinity 字樣：%s" % (bad_tok or "無 ✓"))
    dups = []
    S = json.loads(txt, object_pairs_hook=lambda kv: (dups.extend(k for k, c in collections.Counter(k for k, _ in kv).items() if c > 1), dict(kv))[1])
    print("重複 key：%s" % (dups[:5] or "無 ✓"))
    lst = [l.strip() for l in open(os.path.join(ROOT, "author-kit_1012", "test_images.csv"), encoding="utf-8-sig")][1:]
    lst = [l for l in lst if l]
    miss, extra = set(lst) - set(S), set(S) - set(lst)
    print("test_images.csv %d 張；提交檔 %d 個 key；缺 %d、多 %d %s" % (len(lst), len(S), len(miss), len(extra), (sorted(miss)[:3], sorted(extra)[:3]) if miss or extra else "✓"))
    R = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
    okr = set(R.values()) | {DIODE}
    cnt = collections.Counter(); prob = collections.defaultdict(list); rs = collections.Counter(); per_img_max = 0
    oob = []; size_cache = {}
    for k, objs in S.items():
        per_img_max = max(per_img_max, len(objs))
        if k not in size_cache:
            im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_UNCHANGED)
            size_cache[k] = (im.shape[1], im.shape[0]) if im is not None else None
        W, Hh = size_cache[k] or (None, None)
        G = []
        for i, o in enumerate(objs):
            lab = o.get("label"); cnt[lab] += 1
            if lab not in ("solar_panel", "hotspot", "crack"):
                prob["label"].append((k, i, lab))
            pts = o.get("points")
            if not isinstance(pts, list) or not 2 <= len(pts) <= 100 or any(not isinstance(p, list) or len(p) != 2 for p in pts):
                prob["points"].append((k, i)); continue
            if any(not isinstance(c, (int, float)) or isinstance(c, bool) or not math.isfinite(c) or abs(c) > 1e6 for p in pts for c in p):
                prob["coord"].append((k, i)); continue
            if W:
                xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                if min(xs) < -1 or min(ys) < -1 or max(xs) > W + 1 or max(ys) > Hh + 1:
                    oob.append((k, i, round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1), W, Hh))
            g = poly(pts)
            if g.is_empty or g.area <= 0:
                prob["zero_area"].append((k, i))
            elif not Polygon(pts).is_valid and len(pts) > 2:
                prob["invalid_fixed"].append((k, i))
            G.append((i, g, json.dumps(pts)))
            if lab in ("hotspot", "crack"):
                r = o.get("reason")
                rs[(lab, (r or "")[:14])] += 1
                if not isinstance(r, str) or not r.strip():
                    prob["reason_empty"].append((k, i, lab))
                elif len(r) > 500:
                    prob["reason_long"].append((k, i))
                elif not any("一" <= ch <= "鿿" for ch in r):
                    prob["reason_no_zh"].append((k, i))
                elif r not in okr:
                    prob["reason_unknown"].append((k, i, r[:20]))
        seen = collections.Counter(s for _, _, s in G)
        for s, c in seen.items():
            if c > 1:
                prob["dup_box"].append((k, c))
        for a in range(len(G)):
            for b in range(a + 1, len(G)):
                ga, gb = G[a][1], G[b][1]
                if ga.intersects(gb):
                    inter = ga.intersection(gb).area
                    iou = inter / max(ga.union(gb).area, 1e-9)
                    if iou > 0.9:
                        prob["iou>0.9"].append((k, G[a][0], G[b][0], round(iou, 3)))
    print("物件：%s；單張最多 %d（上限 500）；總數 %d（上限 400,000）" % (dict(cnt), per_img_max, sum(cnt.values())))
    print("超出影像範圍（容許 1 px）：%d 個 %s" % (len(oob), oob[:5]))
    for nm in ("label", "points", "coord", "zero_area", "invalid_fixed", "reason_empty", "reason_long", "reason_no_zh", "reason_unknown", "dup_box", "iou>0.9"):
        v = prob.get(nm, [])
        print("  %-15s %4d %s" % (nm, len(v), v[:4] if v else "✓"))
    print("理由分布：")
    for (lab, r), c in sorted(rs.items(), key=lambda x: -x[1]):
        print("   %-12s %5d  %s…" % (lab, c, r))
    if ref:
        Rf = json.load(open(os.path.join(ROOT, ref), encoding="utf-8"))
        K = json.load(open(os.path.join(HERE, "test_kinds.json")))
        geo = lab_ch = rs_ch = 0; ch = collections.Counter()
        for k in S:
            a, b = Rf.get(k, []), S[k]
            if len(a) != len(b) or any(x["points"] != y["points"] for x, y in zip(a, b)):
                geo += 1; continue
            for x, y in zip(a, b):
                if x["label"] != y["label"]:
                    lab_ch += 1; ch[(K.get(k, "?"), x["label"], y["label"])] += 1
                elif x.get("reason") != y.get("reason") and y["label"] != "solar_panel":
                    rs_ch += 1
        print("和 %s 比：外框不同的影像 %d 張；標籤變更 %d（%s）；理由變更 %d" % (ref, geo, lab_ch, dict(ch), rs_ch))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["sub"], o.get("ref"))
