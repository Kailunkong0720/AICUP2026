# -*- coding: utf-8 -*-
"""12/2 主線：彩色 IR 跨畫面幾何融合（只動外框四角，不動標籤 / 理由）。全自動規則。
同一片實體面板出現在多張互相重疊的彩色畫面；陣列是平面 → 相鄰畫面以單應性矩陣（mv_pairs_color.json 的 H，a→b；b→a 用反矩陣）對應。
對每張彩色圖 a 的每個 4 點面板框（solar_panel / hotspot）：
  把配對畫面 b 中對應面板的四角投影回 a（中心距 < 0.35 × 短邊、四角一一最近配對、平均角點差 < maxd px 才採用），
  融合四角 = (q_a + w × Σ 投影) / (1 + w × n)（w = 每個其他畫面的權重；wtot 模式：其他畫面總權重固定為 wtot）。
裁到影像內（640×512）。輸出新提交檔，其他物件逐位元不動。
用法：python mv_geom_fuse.py base=<提交檔> out=<輸出> [w=1.0] [wtot=] [maxd=4]
"""
import hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def main(base, out, w=1.0, wtot=None, maxd=4.0):
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    pairs = json.load(open(os.path.join(HERE, "mv_pairs_color.json")))
    q = lambda o: np.asarray(o["points"], float)
    idx = {k: [i for i, o in enumerate(S[k]) if o["label"] in ("solar_panel", "hotspot") and len(o["points"]) == 4] for k in {p["a"] for p in pairs} | {p["b"] for p in pairs}}
    proj = {}                                   # (k, i) -> list of projected quads (in k 的座標，角點順序對齊 k 的框)
    def add(src, dst, H):
        A = idx.get(src, []); B = idx.get(dst, [])
        if not A or not B:
            return
        CB = np.array([q(S[dst][i]).mean(0) for i in B]); sb = np.median([min(np.ptp(q(S[dst][i]), 0)) for i in B])
        for i in A:
            qa = q(S[src][i]); P = np.c_[qa, np.ones(4)] @ H.T; P = P[:, :2] / P[:, 2:3]
            dd = np.linalg.norm(CB - P.mean(0), axis=1); j = int(dd.argmin())
            if dd[j] >= 0.35 * sb:
                continue
            qb = q(S[dst][B[j]]); D = np.linalg.norm(qb[:, None] - P[None], axis=2); perm = D.argmin(1)   # qb 每個角 → P 的角
            if len(set(perm)) < 4:
                continue
            Pm = P[perm]
            if np.linalg.norm(Pm - qb, axis=1).mean() >= maxd:
                continue
            proj.setdefault((dst, B[j]), []).append(Pm)          # src 的面板投影到 dst，角點順序對齊 dst 的框
    for p in pairs:
        H = np.array(p["H"]); add(p["a"], p["b"], H); add(p["b"], p["a"], np.linalg.inv(H))
    n_mod = 0; nv = []
    for (k, i), L in proj.items():
        qa = q(S[k][i]); n = len(L); ww = (wtot / n) if wtot is not None else w
        f = (qa + ww * np.sum(L, axis=0)) / (1 + ww * n)
        f[:, 0] = np.clip(f[:, 0], 0, 640); f[:, 1] = np.clip(f[:, 1], 0, 512)
        S[k][i] = dict(S[k][i], points=[[round(float(x), 2), round(float(y), 2)] for x, y in f]); n_mod += 1; nv.append(n)
    path = os.path.join(ROOT, out); assert not os.path.exists(path), "檔名已存在"
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print("融合 %d 個彩色框（每框其他畫面數 中位 %d、平均 %.2f）→ %s（SHA-256 %s）" % (n_mod, int(np.median(nv)), np.mean(nv), out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["out"], float(o.get("w", 1.0)), float(o["wtot"]) if "wtot" in o else None, float(o.get("maxd", 4.0)))
