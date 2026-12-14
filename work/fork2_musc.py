# -*- coding: utf-8 -*-
"""[fork-2] MuSc 跨影像互評分（零樣本、不用標籤）在彩色面板上的 hotspot 分數（12/01，主線指派；本機 5070 Ti）。
論文：Li et al., MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images（ICLR 2024）；
      MuSc-V2（TPAMI 2026）。想法：正常的 patch 在大部分「其他未標註影像」裡都找得到很像的 patch；異常 patch 只在少數影像找得到。
本實作（一片面板 = 一張「影像」）：
  1. 切圖：面板多邊形 minAreaRect 拉正成 112×168（長邊垂直，同 hotspot_cls.warp_panel 的方向規則），RGB、ImageNet 正規化。
  2. 特徵：DINOv2 ViT-B/14 reg4（timm vit_base_patch14_reg4_dinov2.lvd142m，凍結）第 6 / 9 / 12 個 block 的 patch token（8×12 = 96 個 patch），
     LNAMD 式鄰域聚合 r = 1（原值）/ 3（3×3 平均），各自 L2 正規化 → 共 6 組特徵。
  3. 互評分（MSM）：每片查詢面板隨機抽 R = 256 片「其他影像」的參考面板（同一張圖的面板不當參考，避免同圖相似片互相背書；固定種子），
     每個查詢 patch 對每片參考面板取最近 patch 的距離 d = sqrt(2 − 2·cos)，再取 R 個距離中最小 30% 的平均 = 該 patch 的異常分數；
     6 組特徵的 patch 分數平均。
  4. 面板分數：patch 分數最大值（musc，MuSc 預設）；另存 top-5 平均（musc_top5）。
  （RsCIN 分類分數校正：選做，先不做。）
兩組資料分開互評（各自只和同組其他影像比）：
  synth：訓練 IR 用測試色盤上色（conan_synth_color_val.images / colorized，整片真標籤）→ runs/fork2_synth_musc.csv（順序同 conan_synth_pvhsd.csv）
  test ：彩色測試面板（color_base：preds_test_selTC_consq_best.json 的彩色面板多邊形、9_30_test_set 原彩色圖）→ work/fork2_musc_scores.json
用法：python fork2_musc.py synth|test|eval|all [R=256] [keep=0.3]
"""
import csv, json, os, sys, time
os.environ.setdefault("HF_HUB_CACHE", __import__("ext_path").dev("D:/AICUP_ext/hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import numpy as np
import cv2
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RUNS = os.path.join(HERE, "runs")
W, H = 112, 168
LAYERS = [5, 8, 11]
O = dict(a.split("=", 1) for a in sys.argv[2:])
R_REF = int(O.get("R", 256)); KEEP = float(O.get("keep", 0.3)); SEED = 20261201
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def warp(img, pts):
    rect = cv2.minAreaRect(np.asarray(pts, np.float32))
    box = cv2.boxPoints(rect); c = box.mean(0)
    box = box[np.argsort(np.arctan2(box[:, 1] - c[1], box[:, 0] - c[0]))]
    if np.linalg.norm(box[1] - box[0]) > np.linalg.norm(box[2] - box[1]):
        box = np.roll(box, -1, axis=0)
    M = cv2.getPerspectiveTransform(box.astype(np.float32), np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]))
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR)


def crops_synth():
    import conan_synth_color_val as CS
    X, img_id, rows = [], [], []
    for n, (stem, img, shapes) in enumerate(CS.images()):
        col = CS.colorized(stem, img)
        for i, s in enumerate(shapes):
            X.append(warp(col, s["points"])); img_id.append(n); rows.append((stem, i, int(s["label"] == "hotspot")))
    return np.stack(X), np.array(img_id), rows


def crops_test():
    import color_base
    d, keys, sel, by = color_base.load()
    X, img_id, rows = [], [], []
    for n, k in enumerate(sorted(by)):
        im = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        for j in by[k]:
            X.append(warp(im, sel[k][j]["points"])); img_id.append(n); rows.append((k, j))
    return np.stack(X), np.array(img_id), rows


_MODEL = []


def features(X, layer, bs=256):
    """一層的特徵 → 2 張 (N, 96, 768) float16（CPU）：r = 1 / 3，各自 L2 正規化。"""
    import timm
    if not _MODEL:
        _MODEL.append(timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0,
                                        dynamic_img_size=True).cuda().eval())
    m = _MODEL[0]
    out = [[], []]
    with torch.no_grad():
        for b in range(0, len(X), bs):
            x = torch.from_numpy(((X[b:b + bs][..., ::-1].astype(np.float32) / 255.0 - MEAN) / STD).transpose(0, 3, 1, 2).copy()).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f = m.forward_intermediates(x, indices=[layer], output_fmt="NCHW", intermediates_only=True)[0].float()
            for ri, r in enumerate((1, 3)):
                g = f if r == 1 else F.avg_pool2d(f, 3, stride=1, padding=1, count_include_pad=False)
                out[ri].append(F.normalize(g.flatten(2).transpose(1, 2), dim=-1).half().cpu())   # (B, 96, 768)
    return [torch.cat(o) for o in out]


def references(img_id):
    """每張查詢影像一組參考：其他影像的面板隨機 R 片（固定種子；所有特徵組共用）。"""
    rng = np.random.default_rng(SEED)
    return {u: rng.choice(np.where(img_id != u)[0], min(R_REF, int((img_id != u).sum())), replace=False) for u in np.unique(img_id)}


def mutual_one(f, img_id, refs, qchunk=24):
    """一組特徵 f（N, 96, D）的 patch 異常分數 (N, 96)。"""
    N, P = f.shape[:2]
    k = max(1, int(round(KEEP * R_REF)))
    f = f.cuda(); score = torch.zeros(N, P, device="cuda")
    for u, ref in refs.items():
        q = np.where(img_id == u)[0]
        Rf = f[torch.from_numpy(ref).cuda()].reshape(-1, f.shape[-1])                    # (R·96, D)
        for c0 in range(0, len(q), qchunk):
            qq = torch.from_numpy(q[c0:c0 + qchunk]).cuda()
            sim = (f[qq].reshape(-1, f.shape[-1]) @ Rf.T).view(len(qq), P, len(ref), P).amax(-1).float()   # 每片參考取最近 patch
            dist = torch.sqrt(torch.clamp(2 - 2 * sim, min=0))
            score[qq] = dist.topk(k, dim=-1, largest=False).values.mean(-1)               # 最近的 30% 參考面板平均
    out = score.cpu(); del f, score; torch.cuda.empty_cache()
    return out


def mutual_scores(X, img_id):
    """3 層 × r ∈ {1, 3} 共 6 組特徵的 patch 分數平均 → (N, 96)。"""
    refs = references(img_id); t0 = time.time(); acc = None; n = 0
    for layer in LAYERS:
        for f in features(X, layer):
            s = mutual_one(f, img_id, refs); acc = s if acc is None else acc + s; n += 1
            log("  第 %d 層特徵組 %d 完成（%.0f s）" % (layer + 1, n, time.time() - t0))
    return (acc / n).numpy()


def panel_scores(ps):
    return ps.max(1), np.sort(ps, 1)[:, -5:].mean(1)


def run(which):
    t0 = time.time()
    X, img_id, rows = crops_synth() if which == "synth" else crops_test()
    log("%s：%d 片面板、%d 張圖（切圖 %.0f s）" % (which, len(X), len(np.unique(img_id)), time.time() - t0))
    ps = mutual_scores(X, img_id)
    mx, t5 = panel_scores(ps)
    np.save(os.path.join(RUNS, "fork2_musc_%s_patch.npy" % which), ps.astype(np.float16))
    if which == "synth":
        with open(os.path.join(RUNS, "fork2_synth_musc.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["image", "panel", "label", "musc", "musc_top5"])
            for (stem, i, y), a, b in zip(rows, mx, t5):
                w.writerow([stem, i, y, round(float(a), 6), round(float(b), 6)])
        log("→ runs/fork2_synth_musc.csv（%.0f s）" % (time.time() - t0))
    else:
        out, out5 = {}, {}
        for (k, j), a, b in zip(rows, mx, t5):
            out.setdefault(k, {})[str(j)] = round(float(a), 6); out5.setdefault(k, {})[str(j)] = round(float(b), 6)
        json.dump(out, open(os.path.join(HERE, "fork2_musc_scores.json"), "w"))
        json.dump(out5, open(os.path.join(HERE, "fork2_musc_top5_scores.json"), "w"))
        log("→ work/fork2_musc_scores.json、fork2_musc_top5_scores.json（%.0f s）" % (time.time() - t0))


def evaluate():
    """上色訓練集：三場地 AUC / AP，並用 fork3_tail_eval 的尾段指標比較 f3 與 f3 + MuSc。"""
    import hotspot_cls as Hc
    import fork3_tail_eval as T
    from mix_scores import pct_rank
    S, y, fold = T.load()
    M = list(csv.DictReader(open(os.path.join(RUNS, "fork2_synth_musc.csv"), encoding="utf-8")))
    ref = list(csv.DictReader(open(os.path.join(RUNS, "conan_synth_pvhsd.csv"), encoding="utf-8")))
    assert [(r["image"], r["panel"]) for r in M] == [(r["image"], r["panel"]) for r in ref], "順序不同"
    assert np.array_equal(np.array([int(r["label"]) for r in M]), y)
    S["musc"] = np.array([float(r["musc"]) for r in M]); S["musc_top5"] = np.array([float(r["musc_top5"]) for r in M])
    R = {k: pct_rank(v) for k, v in S.items()}
    f3 = (R["dt"] + R["pvhsd"] + R["hsa_r0"]) / 3
    N = len(y)
    combos = {"dt": R["dt"], "musc": R["musc"], "musc_top5": R["musc_top5"], "f3": f3,
              "f3+musc": (3 * f3 + R["musc"]) / 4, "f3+musc_top5": (3 * f3 + R["musc_top5"]) / 4,
              "dt+musc": (R["dt"] + R["musc"]) / 2}
    print("%-14s %6s %6s %20s %20s %8s %s" % ("分數", "AUC", "AP", "fold AUC 0/1/2", "fold AP 0/1/2", "尾段均", "T300K20 T300K50 T600K20 T600K50 T1000K20 T1000K50"))
    for nm, s in combos.items():
        aucs = [Hc.auc(y[fold == f], s[fold == f]) for f in (0, 1, 2)]
        aps = [T.ap(y[fold == f], s[fold == f]) for f in (0, 1, 2)]
        tl = []
        for Tt in (300, 600, 1000):
            for K in (20, 50):
                v = []
                for f in (0, 1, 2):
                    m = fold == f; Tf = int(round(Tt * m.sum() / N)); Kf = max(5, int(round(K * m.sum() / N)))
                    v.append(T.tail(y[m], s[m], f3[m], Tf, Kf))
                tl.append(np.mean(v))
        print("%-14s %6.3f %6.3f %20s %20s %8.3f %s" % (nm, Hc.auc(y, s), T.ap(y, s), " ".join("%.3f" % a for a in aucs),
              " ".join("%.3f" % a for a in aps), np.mean(tl), " ".join("%.3f" % x for x in tl)), flush=True)


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "all"
    if a in ("synth", "all"):
        run("synth")
    if a in ("eval", "all"):
        evaluate()
    if a in ("test", "all"):
        run("test")
