# -*- coding: utf-8 -*-
"""conan-gpu 12/01：Hlimaaa（conan_hl_extract.py 的 YOLO 資料）→ 面板層級 hotspot 資料（同 conan_pv_panels.py 的流程，只用 CPU）。
面板：runs/IR_obb1024 + ir_color.normalize_ir，背景誤偵測過濾 conan_pv_panels.clean；標籤：局部熱點框中心在面板內，或交集 / 框面積 ≥ 0.5 → 1。
群組 = 電廠 + 飛行資料夾；留出 = sha256(群組) mod 5 == 0（約 20%）。
輸出 D:\\AICUP_ext\\Hlimaaa_India\\conan_panels.json（同 PV-HSD 格式）、conan_hl_crops.npz（X / y / grp / val，hotspot_cls.make_input 64×96）
用法：python conan_hl_panels.py [n=0] [viz=12]
"""
import glob, hashlib, json, os, sys, time
import numpy as np
import cv2
import conan_pv_panels as P

ROOT = __import__("ext_path").dev(r"D:\AICUP_ext\Hlimaaa_India")


def main(nmax, nviz):
    from ultralytics import YOLO
    from ir_color import normalize_ir
    import hotspot_cls as H
    H.set_crop(64, 96); H.set_margin(0)
    imgs = sorted(glob.glob(os.path.join(ROOT, "yolo", "images", "*.jpg")))
    if nmax:
        imgs = imgs[::max(1, len(imgs) // nmax)][:nmax]
    model = YOLO(P.MODEL); names = model.names
    out = {}; X, Y, G, V = [], [], [], []; t0 = time.time(); os.makedirs(os.path.join(ROOT, "conan_viz"), exist_ok=True)
    for n, p in enumerate(imgs):
        im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR); h, w = im.shape[:2]
        g = normalize_ir(im); stem = os.path.splitext(os.path.basename(p))[0]; grp = stem.split("__")[0]
        val = int(hashlib.sha256(grp.encode()).hexdigest(), 16) % 5 == 0
        hb = P.yolo_boxes(p.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)[:-4] + ".txt", w, h)
        r = model.predict(g, imgsz=1024, conf=0.25, iou=0.6, max_det=300, device="cpu", verbose=False)[0]
        pans = []
        if r.obb is not None:
            for poly, c, k in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.tolist(), r.obb.cls.tolist()):
                if names[int(k)] != "solar_panel":
                    continue
                pp = poly.astype(np.float32); nb = 0
                for x0, y0, x1, y1 in hb:
                    inside = cv2.pointPolygonTest(pp, ((x0 + x1) / 2, (y0 + y1) / 2), False) >= 0
                    if not inside:
                        box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
                        inside = cv2.intersectConvexConvex(pp, box)[0] / max((x1 - x0) * (y1 - y0), 1e-6) >= 0.5
                    nb += int(inside)
                pans.append(dict(points=np.round(pp, 1).tolist(), conf=round(c, 4), label=int(nb > 0), nbox=nb))
        pans = P.clean(pans)
        out[stem] = dict(group=grp, val=val, panels=pans, nhot=len(hb))
        if pans:
            gray = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY); med, std = H.image_stats(gray, [q["points"] for q in pans])
            for q in pans:
                X.append(H.make_input(gray, q["points"], med, std).astype(np.float16)); Y.append(q["label"]); G.append(grp); V.append(val)
        if n < nviz:
            v = im.copy()
            for q in pans:
                cv2.polylines(v, [np.round(np.array(q["points"])).astype(np.int32)], True, (0, 0, 255) if q["label"] else (0, 255, 0), 1)
            for x0, y0, x1, y1 in hb:
                cv2.rectangle(v, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 0), 1)
            cv2.imencode(".jpg", v)[1].tofile(os.path.join(ROOT, "conan_viz", "%02d_%s.jpg" % (n, stem[-30:])))
        if (n + 1) % 200 == 0:
            print("%d/%d（%.0f s）" % (n + 1, len(imgs), time.time() - t0), flush=True)
    sfx = "_sample" if nmax else ""
    json.dump(out, open(os.path.join(ROOT, "conan_panels%s.json" % sfx), "w"))
    if X:
        np.savez(os.path.join(ROOT, "conan_hl_crops%s.npz" % sfx), X=np.stack(X), y=np.array(Y, np.uint8), grp=np.array(G), val=np.array(V))
    Yv = np.array(Y); Vv = np.array(V, bool)
    print("→ 影像 %d、面板 %d（每圖 %.1f）、hotspot 面板 %d（%.1f%%）；局部框 %d、落在面板內 %d；留出群組面板 %d（正 %d）；%.0f s" % (
        len(out), len(Y), len(Y) / max(len(out), 1), Yv.sum(), 100 * Yv.mean() if len(Yv) else 0, sum(v["nhot"] for v in out.values()),
        sum(q["nbox"] for v in out.values() for q in v["panels"]), Vv.sum(), Yv[Vv].sum() if len(Yv) else 0, time.time() - t0), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("n", 0)), int(o.get("viz", 12)))
