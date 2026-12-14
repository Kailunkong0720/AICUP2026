# -*- coding: utf-8 -*-
"""方法 M：彩色 IR 面板改用旋轉框（YOLO11-OBB）偵測（11/24）。
依據：EO 全部換 OBB 在排行榜 solar 0.94675 → 0.94828（+0.00153，近兩週最大的單次進步）；彩色 IR（200 張、約 16,400 片、900 個 hotspot）
全部在 Public 計分，hotspot 框就是面板框 → 框形改善 solar 和 hotspot 都會動。
流程和現行彩色外框對齊（repro/rebuild_final.ps1 第 1、13～15 步）：
  1. OBB 偵測（輸入 normalize_ir 灰階，同 obb_gray）、信心 ≥ THR
  2. 前景裁切（ovfix_val.fg：彩色 pad 0.5、只裁不擴）→ 殘骸 → 合併 → 重疊
  3. 框數保護 guard：和原本框數相差超過 1 − guard → 整張保留原本的框（密集灰階教訓：遠距離陣列會整排框成一個）
  4. 彩色四角修正 colq（tags ,_s192,_s256，最大值通道）→ residual=2：拿掉所有換框影像合計的全域平移與全域面積變化，
     每片修正後和修正前 IoU ≥ .7、面積比 .8～1.25 才採用（同 color_refine.run_apply）
  5. 標記轉移（同 obb_gray：一對一 IoU 最大且 ≥ 0.3，配不到的 hotspot 原樣保留）
  6. 全域校正（排行榜量出的現行常數，同 color_calib 順序）：全部 dh +0.48、solar dw +0.24、全部 dy −0.08、hotspot dw +0.08 dh −0.05
  6b. debias=1（11/24）：上傳 COL 掉分（solar −0.0022、hotspot −0.0035），新框相對原本的框整體偏大（寬 +0.32、高 +0.51、x +0.26 px，面積 +1.7%）；
      彩色外框對 0.15 px 的整體偏差就很敏感 → 把新框和原本配對框（一對一 IoU ≥ 0.5）的全域中位差（dx, dy, dw, dh）扣掉，只保留每片自己的差異
  7. avg=1：每個新框和原本的框（一對一、IoU ≥ 0.5、都是 4 點）四角逐點平均（兩個獨立估計平均；結構不變時邊界誤差應該變小）
用法：python obb_color.py base=<輸入> out=<輸出> [run=IR_obb1024] [sz=1024] [guard=0.95] [avg=1] [debias=1]
"""
import collections, hashlib, json, os, sys
import numpy as np
from shapely.geometry import Polygon, box

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
sys.path.insert(0, HERE)
import quad_refine as Q
from geom_fg_refine_val import THR
from artifact_fix import artifacts
from merge_fix import merge_image
from overlap_fix import fix_image
from ovfix_val import fg
from ir_color import normalize_ir
from edge_bias import shift_edges
import color_refine as CR

TAGS = ("", "_s192", "_s256")
NAMES = {0: "solar_panel", 1: "hotspot"}
# (only, dx, dy, dw, dh)：color_calib 的現行常數，依產生最終檔時的順序
CALIB = ((None, 0, 0, 0, 0.48), ("solar_panel", 0, 0, 0.24, 0), (None, 0, -0.08, 0, 0), ("hotspot", 0, 0, 0.08, -0.05))


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def align_avg(a, b):
    """兩個四邊形四角平均：b 的角點依循環位移 / 反向選總距離最小的對應方式，再逐點平均。"""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    cands = [np.roll(b, s, 0) for s in range(4)] + [np.roll(b[::-1], s, 0) for s in range(4)]
    bb = min(cands, key=lambda c: float(np.linalg.norm(c - a, axis=1).sum()))
    return (a + bb) / 2


def match_old(new, old):
    """新框 → 原本的框（一對一、IoU 最大且 ≥ 0.5、都是 4 點），回傳 {新框序號: 原框序號}。"""
    OP = [poly(o["points"]) for o in old]; used, m = set(), {}
    for j, o in enumerate(new):
        g = poly(o["points"]); best, bi = 0.5, None
        for i2, h in enumerate(OP):
            if i2 in used or not g.intersects(h) or len(old[i2]["points"]) != 4 or len(o["points"]) != 4:
                continue
            u = g.union(h).area
            v = g.intersection(h).area / u if u > 0 else 0
            if v >= best:
                best, bi = v, i2
        if bi is not None:
            used.add(bi); m[j] = bi
    return m


def main(base, out, run, sz, guard, avg=False, debias=False):
    from ultralytics import YOLO
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    model = YOLO(os.path.join(HERE, "runs", run, "weights", "best.pt"))
    nets = [[CR.load_col(t)] for t in TAGS]
    B = box(0, 0, 640, 512)
    st = collections.Counter()
    pre, ref, imgs, NEW = {}, {}, {}, {}
    for k in sorted(S):
        if kinds[k] != "IRcol_dense":
            continue
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        r = model.predict(normalize_ir(img), imgsz=sz, conf=0.05, iou=0.6, max_det=300, agnostic_nms=True, verbose=False)[0]
        o0 = []
        if r.obb is not None:
            for q, c, cl in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.tolist(), r.obb.cls.tolist()):
                lab = NAMES[int(cl)]
                if c >= THR[lab]:
                    o0.append({"label": lab, "points": np.asarray(q, float).round(1).tolist()})
        f = fg(img, o0, "IR"); d, _ = artifacts(f); f = [o for i, o in enumerate(f) if i not in d]
        f, _ = merge_image(f, 640, 512); f, _ = fix_image(f)
        polys = []
        for o in f:
            g = poly(o["points"]).intersection(B)
            if g.area <= 0 or g.geom_type != "Polygon":
                continue
            if any(g.intersects(h) and g.intersection(h).area / g.union(h).area > 0.5 for h in [poly(p) for p in polys]):
                st["duplicate dropped"] += 1; continue
            polys.append([[float(x), float(y)] for x, y in list(g.exterior.coords)[:-1]])
        if not (guard * len(S[k]) <= len(polys) <= (2 - guard) * len(S[k])):
            st["guard: kept old boxes"] += 1; continue
        pre[k] = [np.asarray(p, np.float64) for p in polys]
        ref[k] = CR.refine_mix(list(TAGS), nets, img, pre[k])
    # residual=2：拿掉全域平移與全域面積變化（同 color_refine.run_apply）
    d0, r0 = [], []
    for k in pre:
        for a, b in zip(pre[k], ref[k]):
            A, Bp = poly(a), poly(b)
            if A.area > 0 and Bp.area > 0:
                d0.append((Bp.centroid.x - A.centroid.x, Bp.centroid.y - A.centroid.y)); r0.append(Bp.area / A.area)
    med = np.median(np.array(d0), 0) if d0 else np.zeros(2); gr = float(np.median(r0)) if r0 else 1.0
    print("全域平移 dx %+.3f dy %+.3f、面積比 %.4f（拿掉）" % (med[0], med[1], gr))
    for k in pre:
        new = []
        for a, b in zip(pre[k], ref[k]):
            A = poly(a)
            n_ = Q.scale_poly(b, 1 / np.sqrt(gr)) - med
            Bn = poly(n_)
            i = A.intersection(Bn).area if A.area > 0 and Bn.area > 0 else 0
            iou = i / (A.area + Bn.area - i + 1e-9)
            if Bn.is_valid and Bn.area > 0 and iou >= .7 and .8 <= Bn.area / max(A.area, 1e-9) <= 1.25:
                p = n_; st["refined"] += 1
            else:
                p = a; st["refine rejected"] += 1
            new.append({"label": "solar_panel", "points": [[float(x), float(y)] for x, y in p]})
        # 標記轉移（一對一，IoU 最大且 ≥ 0.3）
        NP = [poly(o["points"]) for o in new]
        taken, keep = set(), []
        for o in S[k]:
            if o["label"] == "solar_panel":
                continue
            go = poly(o["points"]); best, bj = 0.3, None
            for j, gn in enumerate(NP):
                if j in taken or not go.intersects(gn):
                    continue
                u = go.union(gn).area
                v = go.intersection(gn).area / u if u > 0 else 0
                if v >= best:
                    best, bj = v, j
            if bj is None:
                keep.append(o); st["label kept on old box"] += 1
            else:
                new[bj] = dict(o, points=new[bj]["points"]); taken.add(bj); st["label transferred"] += 1
        # 全域校正（只動新框；保留的舊 hotspot 框已經校正過）
        for j, o in enumerate(new):
            p = o["points"]
            for only, dx, dy, dw, dh in CALIB:
                if only and o["label"] != only:
                    continue
                p = shift_edges(p, dx - dw / 2, dx + dw / 2, dy - dh / 2, dy + dh / 2)
                p = [[float(np.clip(x, 0, 640)), float(np.clip(y, 0, 512))] for x, y in p]
            new[j] = dict(o, points=[[round(x, 2), round(y, 2)] for x, y in p])
        st["images"] += 1; st["old boxes"] += len(S[k]); st["new boxes"] += len(new) + len(keep)
        NEW[k] = (new, keep)
    # 後處理：去全域偏差 / 和原本四角平均（需要全部影像的新框 → 第二輪）
    M = {k: match_old(new, S[k]) for k, (new, keep) in NEW.items()} if (avg or debias) else {}
    if debias:
        dd = []
        for k, (new, keep) in NEW.items():
            for j, i2 in M[k].items():
                g, h = np.asarray(new[j]["points"]), np.asarray(S[k][i2]["points"])
                gx0, gy0, gx1, gy1 = g[:, 0].min(), g[:, 1].min(), g[:, 0].max(), g[:, 1].max()
                hx0, hy0, hx1, hy1 = h[:, 0].min(), h[:, 1].min(), h[:, 0].max(), h[:, 1].max()
                dd.append((gx0 - hx0, gx1 - hx1, gy0 - hy0, gy1 - hy1))
        dL, dR, dT, dB = np.median(np.array(dd), 0)
        print("去全域偏差：左 %+.3f 右 %+.3f 上 %+.3f 下 %+.3f px（新框 − 原本，扣掉）" % (dL, dR, dT, dB))
        for k, (new, keep) in NEW.items():
            for j, o in enumerate(new):
                p = shift_edges(o["points"], -dL, -dR, -dT, -dB)
                new[j] = dict(o, points=[[round(float(np.clip(x, 0, 640)), 2), round(float(np.clip(y, 0, 512)), 2)] for x, y in p])
    if avg:
        for k, (new, keep) in NEW.items():
            for j, o in enumerate(new):
                if j not in M[k]:
                    st["avg: no partner"] += 1; continue
                st["avg: averaged"] += 1
                q = align_avg(o["points"], S[k][M[k][j]]["points"])
                new[j] = dict(o, points=[[round(float(x), 2), round(float(y), 2)] for x, y in q])
    for k, (new, keep) in NEW.items():
        S[k] = new + keep
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["base"], o["out"], o.get("run", "IR_obb1024"), int(o.get("sz", 1024)), float(o.get("guard", 0.95)), o.get("avg") == "1",
         o.get("debias") == "1")
