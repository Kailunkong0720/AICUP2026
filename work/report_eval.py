# -*- coding: utf-8 -*-
"""報告用留出驗證（12/10）：104 張留出影像（val_ids.txt，EO + IR 共 208 張）走和正式檔相同的主流程。
  外框：YOLO11m-seg（runs/EO、runs/IR，訓練時排除這 104 張）→ 多邊形化簡 → 前景裁切 → 殘骸 / 合併 / 重疊規則 → 四角點修正（EO 128+192+256、IR 128+192，訓練時排除這 104 張）
  IR hotspot：分組留出的 4 個 ConvNeXt（of{k}_sw_lr1aug_s0/1、of{k}_sw_cslr1_s0/1；該場地整組沒進訓練）平均機率 ≥ 0.5
  根因：EO 孿生影像有 crack → 破裂句；亮帶 strip ≥ 1.0 且 uni ≥ 0.85 → 二極體句；其他 → 隱裂句；crack 依區域亮度分淺 / 深色句
  不含測試集專用的步驟（自我訓練、彩色流程、排行榜校準）。
輸出：report/eval_val.json（每張圖預測、GT、分數）、印出官方公式的本地分數
用法：python report_eval.py
"""
import collections, json, os, pickle, sys, time
import numpy as np, cv2, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
import official_metric as M, quad_refine as Q, hotspot_cls as H, strip_feat as F
from ovfix_val import fg
from geom_fg_refine_val import poly_v2, THR
from artifact_fix import artifacts
from merge_fix import merge_image
from overlap_fix import fix_image
TR = os.path.join(ROOT, "9_16_train_set", "train"); R = json.load(open(os.path.join(HERE, "reasons_TC.json"), encoding="utf-8"))
DIODE = "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。"


def main():
    raw = pickle.load(open(__import__("ext_path").ext("geom_val_raw.pkl", r"D:\codextaiyang\cache\geom_val_raw.pkl"), "rb")); folds = json.load(open(os.path.join(HERE, "folds.json"))); fo = {i: k for k, v in folds.items() for i in v}
    nets = {"EO": Q.load_groups("EO", ",_s192,_s256"), "IR": Q.load_groups("IR", ",_s192")}
    pred, stage = {}, {}; t0 = time.time()
    for (m, i), objs in sorted(raw.items()):
        img = Q.imread(os.path.join(TR, m, "image", i + ".jpg")); W, Hh = (1920, 1080) if m == "EO" else (640, 512)
        o0 = [{"label": o["label"], "points": poly_v2(o["xy"], m), "conf": o["conf"]} for o in objs if o["conf"] >= THR[o["label"]]]
        o0 = [o for o in o0 if o["points"]]
        f = fg(img, o0, m); d, _ = artifacts(f); f = [o for k, o in enumerate(f) if k not in d]; f, _ = merge_image(f, W, Hh); f, _ = fix_image(f)
        q = Q.refine_groups(nets[m], img, [o["points"] for o in f])
        k = "train/%s/image/%s.jpg" % (m, i)
        stage[k] = {"yolo": [dict(label=o["label"], points=[[float(a), float(b)] for a, b in o["points"]]) for o in o0],
                    "rules": [dict(label=o["label"], points=[[float(a), float(b)] for a, b in o["points"]]) for o in f]}
        pred[k] = [dict(label=o["label"] if m == "EO" else "solar_panel", points=[[round(float(a), 2), round(float(b), 2)] for a, b in p]) for o, p in zip(f, q)]
    cls = {}
    for (m, i) in sorted(raw):
        if m != "IR": continue
        k = "train/IR/image/%s.jpg" % i; v = pred[k]
        if not v: continue
        g = H.read_gray(os.path.join(TR, "IR", "image", i + ".jpg")); P = [o["points"] for o in v]; med, std = H.image_stats(g, P)
        X = np.stack([H.make_input(g, p, med, std) for p in P]); fk = fo[i] if fo[i] != "3" else "0"      # fold 3 沒有 hotspot、沒有專屬模型
        names = ["of%s_%s" % (fk, t) for t in ("sw_lr1aug_s0", "sw_lr1aug_s1", "sw_cslr1_s0", "sw_cslr1_s1")]
        for n in names:
            if n not in cls: cls[n] = H.load_classifier(n)
        s = np.mean([H.predict(cls[n], X) for n in names], 0)
        eo = any(o["label"] == "crack" for o in pred["train/EO/image/%s.jpg" % i]); sc = F.image_scale(g, P); ax = F.axis_of(P)
        for o, z in zip(v, s):
            o["score"] = round(float(z), 4)
            if z >= 0.5:
                ft = F.feats(g, o["points"], sc, ax); o["label"] = "hotspot"; o["feat"] = [round(float(x), 3) for x in ft[:3]] if ft is not None else None
                c, u = (ft[0], ft[1]) if ft is not None else (0, 0)
                o["reason"] = R["hotspot_eo_crack"] if eo else (DIODE if c * u >= 1.0 and u >= 0.85 else R["hotspot_eo_ok"])
    for k, v in pred.items():
        if "/EO/" not in k: continue
        g = cv2.cvtColor(Q.imread(os.path.join(ROOT, "9_16_train_set", *k.split("/"))), cv2.COLOR_BGR2GRAY)
        for o in v:
            if o["label"] == "crack":
                mk = np.zeros(g.shape, np.uint8); cv2.fillPoly(mk, [np.round(np.array(o["points"])).astype(np.int32)], 1); b = float(g[mk > 0].mean()); o["bright"] = b
                o["reason"] = R["crack_light" if b >= LIGHT else "crack_dark"]
    ids = open(os.path.join(HERE, "val_ids.txt")).read().split(); gt = M.load_train_gt(ids); refs = M.build_refs(ids)
    out = {}
    for st in ("yolo", "rules"):
        P = {k: v[st] for k, v in stage.items()}; t, per = M.f1_tiou({k: [dict(o, label="solar_panel" if o["label"] == "hotspot" else o["label"]) for o in v] for k, v in P.items()}, gt); out[st] = per
    res = M.score(pred, gt, refs); out["final"] = res
    def only(f): return {k: [dict(o, label="x") for o in v] for k, v in f.items()}
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float)); print("秒", round(time.time() - t0, 1))
    tp = fp = fn = 0; by = collections.defaultdict(lambda: [0, 0, 0])
    import csv
    G = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8-sig"))}
    for lab in ("hotspot", "crack"):
        by = collections.defaultdict(lambda: [0, 0, 0])
        for k in gt:
            i = k.split("/")[-1][:-4]; A = {k: [o for o in pred[k] if o["label"] == lab]}; B = {k: [o for o in gt[k] if o["label"] == lab]}
            n = len(M.match(A, B, [k])); b = by[G[i]]; b[0] += n; b[1] += len(A[k]) - n; b[2] += len(B[k]) - n
        print(lab, "各場地 [TP, FP, FN]：", {g: v for g, v in sorted(by.items()) if sum(v)}, "合計", np.sum(list(by.values()), 0).tolist())
    os.makedirs(os.path.join(ROOT, "report"), exist_ok=True)
    json.dump({"pred": pred, "stage": stage, "summary": json.loads(json.dumps(out, default=float))}, open(os.path.join(ROOT, "report", "eval_val.json"), "w", encoding="utf-8"), ensure_ascii=False)


LIGHT = 150   # build_submission.CRACK_LIGHT_THR
if __name__ == "__main__":
    LIGHT = float(dict(a.split("=", 1) for a in sys.argv[1:]).get("light", 150))
    main()
