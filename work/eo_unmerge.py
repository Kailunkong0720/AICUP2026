# -*- coding: utf-8 -*-
"""EO 合併框退回（11/25）：新 EO 旋轉框模型（1920 / L / 全資料重訓）會把「亮色、有白色接縫」的相鄰 2～4 片面板框成一個大框
（目視 test_041 / 211 / 522 / 257：2×2 四片框成一個；最終檔分對）。
規則（不看答案、不指定影像）：new 檔的每張 EO 圖，new 的框若「吞掉」ref 檔 2 個以上的框（每個 ref 框面積 > 50% 落在這個 new 框內）
→ 刪掉這個 new 框、改放那些 ref 框（標記 / 理由沿用 ref）；其餘 new 框不變。非 EO 影像不動。
用法：python eo_unmerge.py new=submission_AUTO_OBBT_EOP_ALL.json ref=FINAL_submission_AUTO_OBBT_EOP.json out=<輸出>
"""
import collections, hashlib, json, os, sys
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def main(new, ref, out, kinds=("EO",)):
    N = json.load(open(os.path.join(ROOT, new), encoding="utf-8"))
    R = json.load(open(os.path.join(ROOT, ref), encoding="utf-8"))
    K = json.load(open(os.path.join(HERE, "test_kinds.json")))
    st = collections.Counter()
    for k in sorted(N):
        if K[k] not in kinds or N[k] == R[k]:
            continue
        GR = [poly(o["points"]) for o in R[k]]
        keep, add, used = [], [], set()
        for o in N[k]:
            g = poly(o["points"])
            m = [j for j, h in enumerate(GR) if j not in used and g.intersects(h) and g.intersection(h).area > 0.5 * h.area]
            if len(m) >= 2:
                used.update(m); add += [R[k][j] for j in m]
                st["merged box replaced"] += 1; st["ref boxes restored"] += len(m)
            else:
                keep.append(o)
        if add:
            st["images"] += 1
            N[k] = keep + add
    path = os.path.join(ROOT, out)
    json.dump(N, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["new"], o["ref"], o["out"])
