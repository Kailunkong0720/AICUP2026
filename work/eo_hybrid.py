# -*- coding: utf-8 -*-
"""EO 混合：OBB 決定「有哪些面板」，分割流程決定「每片的邊界」（11/24）。
依據（沒看過的 G01 + G07，eo_g0107_dump.pkl，同正式流程修正後）：全部分割 0.9849、全部 OBB 0.9857、四角平均 0.9861、
**OBB 框組 + 有對應（一對一 IoU ≥ 0.5、都是 4 點）的面板改用分割框四角 0.9864**（斜拍 0.9560 → 0.9596、G07 0.9865 → 0.9880）。
→ OBB 的進步來自面板組成（漏框 / 合併 / 切錯較少），每片邊界分割流程略準。
做法（不看答案、不指定影像）：對每張 EO 圖，obb 檔（EO 旋轉框流程的最終輸出，例 EOP）的每個框找 base 檔（原本分割流程的最終輸出）
一對一 IoU 最大且 ≥ 0.5 的框（不限點數）→ 改用 base 框的外框（標記 / 理由沿用 obb 檔）；沒有對應的維持 OBB 框。兩檔相同的圖不變。
kinds=（11/24）：要處理的影像種類（test_kinds.json；預設 EO）。IRgray_close：base = 正式流程（邊界由自我訓練修正模型 + 排行榜驗證），
  obb = 灰階近拍全部 OBB 的流程輸出（submission_AUTO_OBB.json）→ 只採用 OBB 在面板組成上的差異（01 號整批換 OBB 把組成與邊界混在一起，solar −0.00022）。
avg=1（11/25）：有對應的框改用兩邊四角逐點平均（兩邊都是 4 點才平均，否則用 base 的外框）。用在兩個 OBB 模型（m / l）的邊界集成：
  EOH 排行榜證明 OBB 的邊界比分割流程好 → 兩個獨立的 OBB 估計平均，誤差應該更小（分割 + OBB 平均時分割那一半比較差，不同）。
min_iou=（11/25，預設 0.5）：配對門檻。EOH 的 0.5 讓 144 對 IoU 0.5～0.8（結構不同：合併 / 切半）也被換掉 →
  只想比較「同一片面板的邊界」時用 0.9。
用法：python eo_hybrid.py base=work/auto_obbt/a15_IJ.json obb=work/auto_obbt_eop/a16_pick.json out=<輸出> [kinds=EO]
"""
import collections, hashlib, json, os, sys
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def align_avg(a, b):
    """兩個四邊形四角平均：b 的角點依循環位移 / 反向選總距離最小的對應方式，再逐點平均（同 obb_color.align_avg）。"""
    import numpy as np
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    cands = [np.roll(b, s, 0) for s in range(4)] + [np.roll(b[::-1], s, 0) for s in range(4)]
    bb = min(cands, key=lambda c: float(np.linalg.norm(c - a, axis=1).sum()))
    return [[round(float(x), 2), round(float(y), 2)] for x, y in (a + bb) / 2]


def main(base, obb, out, kinds=("EO",), into=None, avg=False, min_iou=0.5):
    A = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    B = json.load(open(os.path.join(ROOT, obb), encoding="utf-8"))
    K = json.load(open(os.path.join(HERE, "test_kinds.json")))
    # into：輸出以這個檔為底（只替換 kinds 的影像）；預設以 obb 檔為底（EO 版：obb 檔就是最終檔）
    OUT = json.load(open(os.path.join(ROOT, into), encoding="utf-8")) if into else B
    st = collections.Counter()
    for k in sorted(B):
        if K[k] not in kinds or A[k] == B[k]:
            continue
        st["images"] += 1
        PA = [poly(o["points"]) for o in A[k]]; used = set(); new = []
        for o in B[k]:
            g = poly(o["points"]); best, bi = min_iou, None
            for j, h in enumerate(PA):
                # 11/24 第二版：不要求 4 點（取代邊界不需要角點對應；第一版因點數不同漏配 EO 546 / IR 277 框，讓 OBB 邊界混進來）
                if j in used or not g.intersects(h):
                    continue
                v = g.intersection(h).area / g.union(h).area
                if v >= best:
                    best, bi = v, j
            if bi is None:
                new.append(o); st["kept OBB box (no partner)"] += 1
            else:
                used.add(bi)
                if avg and len(o["points"]) == 4 and len(A[k][bi]["points"]) == 4:
                    new.append(dict(o, points=align_avg(o["points"], A[k][bi]["points"]))); st["corners averaged"] += 1
                else:
                    new.append(dict(o, points=A[k][bi]["points"])); st["seg outline used"] += 1
        OUT[k] = new
    path = os.path.join(ROOT, out)
    json.dump(OUT, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["obb"], o["out"], tuple(o.get("kinds", "EO").split(",")), o.get("into"), o.get("avg") == "1",
         float(o.get("min_iou", 0.5)))
