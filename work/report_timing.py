# -*- coding: utf-8 -*-
"""報告用：在全部 1,392 張測試影像上量測主要模型的推論時間與 PyTorch 尖峰 GPU 記憶體（12/10）。只量測，不寫任何預測檔。
用法：python report_timing.py"""
import glob, json, os, sys, time
import numpy as np, cv2, torch
from ultralytics import YOLO
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from ir_color import normalize_ir
import quad_refine as Q, hotspot_cls as H
rd = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), 1)
res = []
def rec(name, n, t0):
    torch.cuda.synchronize(); s = time.time() - t0; m = torch.cuda.max_memory_allocated() / 2**30; r = torch.cuda.max_memory_reserved() / 2**30
    res.append(dict(step=name, images=n, sec=round(s, 1), ms_per_image=round(1000 * s / n, 1), peak_alloc_gb=round(m, 2), peak_reserved_gb=round(r, 2))); print(res[-1], flush=True); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
def yolo(name, run, mod, sz, obb=False):
    fs = sorted(glob.glob(os.path.join(ROOT, "9_30_test_set", "test", mod, "image", "*.jpg"))); m = YOLO(os.path.join(HERE, "runs", run, "weights", "best.pt")); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    for f in fs:
        im = rd(f); im = normalize_ir(im) if mod == "IR" else im
        m.predict(im, imgsz=sz, conf=0.05, iou=0.6, max_det=300, verbose=False, **({} if obb else {"retina_masks": True}))
    rec(name, len(fs), t0)
yolo("YOLO11m-seg IR 640", "IR", "IR", 640)
yolo("YOLO11m-seg EO 1280 (crack)", "EO", "EO", 1280)
yolo("YOLO11l-seg EO 1920 (panel)", "EO_all_L", "EO", 1920)
yolo("YOLO11m-obb EO 1280", "EO_obb", "EO", 1280, True)
S = json.load(open(glob.glob(os.path.join(ROOT, "submission_*_ENSA0R30_RA20.json"))[0], encoding="utf-8"))
for mod, spec in (("EO", "_sp,_s192sp,_s256sp"), ("IR", "_sp,_s192sp,_s256sp")):
    nets = Q.load_groups(mod, spec); torch.cuda.reset_peak_memory_stats(); t0 = time.time(); ks = [k for k in S if "/%s/" % mod in k and S[k]]
    for k in ks: Q.refine_groups(nets, rd(os.path.join(ROOT, "9_30_test_set", *k.split("/"))), [o["points"] for o in S[k]])
    rec("Corner regression x3 " + mod, len(ks), t0); del nets
ks = [k for k in S if "/IR/" in k and S[k]]; ms = [H.load_classifier(n) for n in ["all_sw_lr1aug_s%d" % i for i in range(4)] + ["all_sw_cslr1_s%d" % i for i in range(4)]]; torch.cuda.reset_peak_memory_stats(); t0 = time.time()
for k in ks:
    g = H.read_gray(os.path.join(ROOT, "9_30_test_set", *k.split("/"))); P = [o["points"] for o in S[k]]; a, b = H.image_stats(g, P); X = np.stack([H.make_input(g, p, a, b) for p in P])
    for m in ms: H.predict(m, X)
rec("ConvNeXt x8 hotspot classifier", len(ks), t0)
json.dump(res, open(os.path.join(ROOT, "report", "timing.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
