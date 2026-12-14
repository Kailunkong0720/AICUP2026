# -*- coding: utf-8 -*-
"""EO 逐張選擇規則（11/19）：兩條全自動流程的最終輸出逐張比較 —— 原本流程（auto_chain obb=tilt）vs EO 旋轉框流程（obb=tilt eo=all）。
EO 旋轉框在排行榜大升（solar +0.00153），但少數圖出錯（反光線把面板切成「細長條 + 本體」、小面板陣列變碎框）。
規則只看框本身（不看答案、不指定影像）：每張 EO 圖兩邊各自算「框面積離散度」= log 面積的標準差（eo_pick_eval.spread；
正常陣列每片大小接近 → 小，混進細長條 / 碎片 → 大），OBB 那邊比原本大 margin 以上 → 這張用原本流程的框。
在 OBB 步驟（流程前段）比較會誤判：OBB 把紋路不同的面板切兩半、後面的 C 半片合併會合回去 → 要在流程最後比較。
驗證（沒看過的 G01 + G07，eo_pick_eval.py，分割 vs OBB 修正後）：全部 OBB 0.9857 → 規則 margin 0.05 **0.9869**（退回 5 / 346 張）、0.10 0.9866。
用法：python eo_pick.py base=<原本流程最終> obb=<EO 旋轉框流程最終> out=<輸出> [margin=0.05]
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eo_pick_eval import spread


def main(base, obb, out, margin):
    A = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    B = json.load(open(os.path.join(ROOT, obb), encoding="utf-8"))
    S, back = {}, []
    for k in sorted(B):
        S[k] = B[k]
        if "/EO/" not in k:
            continue
        pa = [o["points"] for o in A[k]]; pb = [o["points"] for o in B[k]]
        sa, sb = spread(pa), spread(pb)
        if sb - sa > margin:
            S[k] = A[k]
            back.append("%s %.2f→%.2f n %d→%d" % (k.split("/")[-1], sa, sb, len(pa), len(pb)))
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("用原本流程的框 %d 張：%s" % (len(back), back))
    print("→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["obb"], o["out"], float(o.get("margin", 0.05)))
