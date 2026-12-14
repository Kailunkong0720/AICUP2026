# -*- coding: utf-8 -*-
"""方法 L：灰階 IR 面板改用旋轉框（YOLO11-OBB）偵測（11/19）。
依據：沒看過的場景（G01 + G07 留出，`g0107_eval.py`）同一正式流程修正後 F1-TIoU 分割 0.9280 → OBB 0.9728
（斜拍 0.9015 → 0.9653、正拍 0.9309 → 0.9736）；測試集和訓練集幾乎是不同場地。
每張灰階近拍 IR 測試圖（test_kinds：IRgray_close；11/19 第一版也做密集 → 測試集密集圖大量漏框（例如 test_556 84 → 42 片），
密集維持原本的框；彩色不動）：
  1. runs/IR_obb（942 / 104 切分、和 runs/IR 同超參數、依 104 張留出圖選最佳輪）偵測，前處理同 infer.py（normalize_ir），
     信心 ≥ THR（solar / hotspot 0.65）→ 四角
  2. 同正式流程的前處理：前景裁切（近拍 pad 0.5、密集 1.0）→ 殘骸 → 合併 → 重疊（ovfix_val.fg / artifacts / merge_image / fix_image）
  3. 正式灰階自我訓練修正模型（_sp、_s192sp、_s256sp 平均）修正 1 次 → 裁到影像內
  4. 標記轉移：base 裡的 hotspot（含理由）依重疊配到新框（IoU 最大且 ≥ 0.3，一對一）；配不到的 hotspot 框原樣保留（選片不變）
新框其餘都是 solar_panel；物件順序 = 新框（依偵測順序）+ 沒配到的 hotspot。
用法：python obb_gray.py base=FINAL_submission_AUTO.json out=submission_OBBgray.json [run=IR_obb] [tilt=25（只做陣列傾斜 > 25° 的圖）]
      python obb_gray.py ... kinds=IRgray_dense run=IR_obb1024 sz=1024 guard=0.95（11/19 密集灰階：密集場地留出驗證 OBB 1024 0.9578 vs 分割 0.9477；
                             測試集遠距離密集圖會把整排框成一個 → 框數相差 > 5% 的圖保留原本的框）
      python obb_gray.py ... kinds=EO run=EO_obb tilt=25   （11/19 EO 版：1280、不做 normalize_ir、fg EO 0.5、1920×1080、EO _sp 修正，
                                                            crack（含理由）依重疊轉移，同 hotspot）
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

TAGS = ("_sp", "_s192sp", "_s256sp")
# ref=（11/25）：四角修正模型。sp = 測試集自我訓練學生（預設，偽標註來自分割流程的測試輸出）；
#   t = 老師（只用訓練集 GT 訓練：""、_s192、_s256）；0 = 不修正（OBB 原始四角）。
#   依據：EOH（OBB 組成 + 分割邊界）排行榜 solar −0.00116 → OBB 自己的邊界比分割流程好；學生模型學的是分割流程在測試圖上的邊界，可能把 OBB 邊界拉回去。
REFS = {"sp": TAGS, "t": ("", "_s192", "_s256"), "0": ()}
NAMES = {"IR": {0: "solar_panel", 1: "hotspot"}, "EO": {0: "solar_panel", 1: "crack"}}


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def tilt_of(objs):
    """陣列傾斜角（0～45°）：正常框（4 點、矩形度 ≥ .9）邊的方向對 90° 取餘數後的圓形中位（四條邊結果相同），和影像邊的夾角。
    （11/19 第一版用長邊方向：近拍的大面板接近正方形，長短邊判斷不穩 → 正拍圖被算成 45°。）"""
    P = [poly(o["points"]) for o in objs if o["label"] != "crack" and len(o["points"]) == 4]
    P = [g for g in P if g.area > 0 and g.area / g.minimum_rotated_rectangle.area >= 0.9]
    if len(P) < 2:
        return 0.0
    angs = []
    for g in P:
        c = np.array(g.minimum_rotated_rectangle.exterior.coords)[:2]
        e = c[1] - c[0]
        angs.append(np.degrees(np.arctan2(e[1], e[0])) % 90)
    # 圓形中位（週期 90°）：和其他角度距離總和最小的那個（少數亂框不會把方向拉偏；test_072 的跨格大框是正的）
    d = lambda a, b: min(abs(a - b) % 90, 90 - abs(a - b) % 90)
    t = min(angs, key=lambda a: sum(d(a, b) for b in angs))
    return min(t, 90 - t)


def main(base, out, run, kinds_sel=("IRgray_close",), tilt_min=None, sz=None, guard=None, ref="sp"):
    from ultralytics import YOLO
    S = json.load(open(os.path.join(ROOT, base), encoding="utf-8"))
    kinds = json.load(open(os.path.join(HERE, "test_kinds.json")))
    mod = "EO" if kinds_sel == ("EO",) else "IR"
    W, H, SZ = (1920, 1080, 1280) if mod == "EO" else (640, 512, 640)
    SZ = sz or SZ      # 11/19：密集灰階用 1024 訓練的 OBB（runs/IR_obb1024）→ sz=1024
    model = YOLO(os.path.join(HERE, "runs", run, "weights", "best.pt"))
    nets = [Q.load_net(mod, t) for t in REFS[ref]]
    B = box(0, 0, W, H)
    st = collections.Counter()
    for k in sorted(S):
        if kinds[k] not in kinds_sel:
            continue
        if tilt_min is not None and tilt_of(S[k]) <= tilt_min:
            continue                  # 11/19 斜拍限定：整批換 OBB 在排行榜小輸（0.8911405），只用在陣列傾斜 > tilt_min 的圖
        img = Q.imread(os.path.join(ROOT, "9_30_test_set", *k.split("/")))
        if os.environ.get("OBB_DEBUG"):
            print("..", k, flush=True)     # 11/19 偵錯：崩潰時看停在哪張（不影響輸出）
        # agnostic_nms（11/19）：OBB 有 solar / hotspot 兩類，分類別抑制會把同一片面板框兩次（IoU 1.00 的重複框）
        r = model.predict(normalize_ir(img) if mod == "IR" else img, imgsz=SZ, conf=0.05, iou=0.6, max_det=300, agnostic_nms=True, verbose=False)[0]
        o0 = []
        if r.obb is not None:
            for q, c, cl in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.tolist(), r.obb.cls.tolist()):
                lab = NAMES[mod][int(cl)]
                if c >= THR[lab]:
                    o0.append({"label": lab, "points": np.asarray(q, float).round(1).tolist()})
        f = fg(img, o0, mod); d, _ = artifacts(f); f = [o for i, o in enumerate(f) if i not in d]
        f, _ = merge_image(f, W, H); f, _ = fix_image(f)
        polys = [o["points"] for o in f]
        if polys and nets:
            rs = [Q.refine(n, img, polys, iters=1) for n in nets]
            polys = [sum(x[i] for x in rs) / len(rs) for i in range(len(polys))]
        new, NG = [], []
        for p in polys:
            g = poly(np.asarray(p).tolist()).intersection(B)
            if g.area <= 0 or g.geom_type != "Polygon":
                continue
            # 去重（11/19）：修正後和已收的框 IoU > 0.5 → 重複（官方算法裡只有一個算分），保留先出現的（偵測信心較高）
            if any(g.intersects(h) and g.intersection(h).area / g.union(h).area > 0.5 for h in NG):
                st["duplicate dropped"] += 1; continue
            NG.append(g)
            new.append({"label": "solar_panel", "points": [[round(float(x), 2), round(float(y), 2)] for x, y in list(g.exterior.coords)[:-1]]})
        # 框數保護（11/19 guard=0.95）：測試集遠距離密集圖面板很小，OBB 1024 會把整排面板框成一個（test_556 84 → 5）
        # → OBB 框數和原本相差超過 1 − guard 就整張保留原本的框
        if guard is not None and not (guard * len(S[k]) <= len(new) <= (2 - guard) * len(S[k])):
            st["guard: kept old boxes"] += 1; continue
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
        st["images"] += 1; st["old boxes"] += len(S[k]); st["new boxes"] += len(new) + len(keep)
        S[k] = new + keep
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    print(dict(st), "→ %s（SHA-256 %s）" % (out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("base", "FINAL_submission_AUTO.json"), o["out"], o.get("run", "IR_obb"), tuple(o.get("kinds", "IRgray_close").split(",")),
         float(o["tilt"]) if "tilt" in o else None, int(o["sz"]) if "sz" in o else None,
         float(o["guard"]) if "guard" in o else None, o.get("ref", "sp"))
