# -*- coding: utf-8 -*-
"""外部 Roboflow 熱影像 → 「面板 + hotspot 標籤」（和比賽一樣以整片模組為單位）。

外部資料的框是熱點本身（很小），比賽是框整片模組 → 用我們的 IR 面板模型（runs/IR）在外部影像上找面板，
面板裡有 hotspot 類框的中心點 → hot=1；只有 diode / 鳥糞 / 其他類框 → amb=1（定義不確定，訓練時不當負樣本）；
完全沒有框 → 負樣本。
去重：Roboflow 的 train 每張原圖有 3 個增強版本（檔名 .rf. 前段相同）→ 每張原圖只取一張（valid/test 沒增強，優先）；
RIO 包含 spii 全部 → 只用 RIO + drone 中 RIO 沒有的原圖。
分組（之後 GroupKFold 用，避免同一段影片的相鄰影格同時出現在訓練和驗證）：檔名去掉數字後的前 12 字。
用法：python ext_build.py [threads=12] [conf=0.25]
輸出：ext_panels.json  { "<ds>/<split>/<檔名>": {"path","ds","group","eval","panels":[{"points","conf","hot","amb"}],
                                                 "n_hot_box","n_hot_box_cov"} }
"""
import json, os, re, sys, time
import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ir_color import normalize_ir
from infer import to_polygon_v2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_EXT = __import__("ext_path").dev(r"D:\太陽面板extradata")
DS = [("rio", "Drone Solar Panel Detecton.v1i.yolov11"), ("drone", "drone.v1i.yolov11")]
HOT = {"hotspot", "hot module", "hotmodule", "0", "2"}           # drone 的 '0' / '2' 和 spii 同圖比對都是 hotspot
AMB = {"diode", "droppings", "hot string", "hotstring", "reversed polarity", "shading"}


def src_id(name):
    return name.split(".rf.")[0]


def group_of(sid):
    return re.sub(r"\d+", "", sid)[:12]


def collect():
    items, seen = [], set()
    for tag, folder in DS:
        names = yaml.safe_load(open(os.path.join(ROOT_EXT, folder, "data.yaml"), encoding="utf-8"))["names"]
        for split in ("valid", "test", "train"):            # 沒增強的 split 優先
            idir = os.path.join(ROOT_EXT, folder, split, "images")
            if not os.path.isdir(idir):
                continue
            for f in sorted(os.listdir(idir)):
                sid = src_id(f)
                lf = os.path.join(ROOT_EXT, folder, split, "labels", os.path.splitext(f)[0] + ".txt")
                if sid in seen or not os.path.exists(lf):    # 沒有標註檔的不知道是負樣本還是沒標 → 不用
                    continue
                seen.add(sid)
                boxes = []
                for r in open(lf).read().split("\n"):
                    r = r.split()
                    if len(r) >= 5:
                        v = list(map(float, r[1:]))
                        xs, ys = (v[0::2], v[1::2]) if len(v) > 4 else ([v[0]], [v[1]])
                        boxes.append((names[int(r[0])], float(np.mean(xs)), float(np.mean(ys))))
                items.append(dict(key="%s/%s/%s" % (tag, split, f), path=os.path.join(idir, f), ds=tag,
                                  group=group_of(sid), eval=split != "train", boxes=boxes))
    return items


def main(threads=12, conf=0.25):
    torch.set_num_threads(threads)
    items = collect()
    print("外部原圖 %d 張（valid/test %d）" % (len(items), sum(i["eval"] for i in items)), flush=True)
    model = YOLO(os.path.join(HERE, "runs", "IR", "weights", "best.pt"))
    out, t0 = {}, time.time()
    for n, it in enumerate(items):
        img = cv2.imdecode(np.fromfile(it["path"], np.uint8), cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        r = model.predict(normalize_ir(img), imgsz=640, conf=conf, iou=0.6, max_det=300, retina_masks=True,
                          agnostic_nms=True, verbose=False, device="cpu")[0]
        panels = []
        if r.masks is not None:
            for xy, c in zip(r.masks.xy, r.boxes.conf.tolist()):
                p = to_polygon_v2(xy, "IR")
                if p:
                    panels.append({"points": p, "conf": round(c, 3), "hot": 0, "amb": 0})
        cov = 0
        for name, x, y in it["boxes"]:
            pt = (x * W, y * H)
            hit = False
            for p in panels:
                if cv2.pointPolygonTest(np.asarray(p["points"], np.float32), pt, False) >= 0:
                    hit = True
                    if name in HOT:
                        p["hot"] = 1
                    else:
                        p["amb"] = 1
            cov += hit and name in HOT
        out[it["key"]] = dict(path=it["path"], ds=it["ds"], group=it["group"], eval=it["eval"], panels=panels,
                              n_hot_box=sum(b[0] in HOT for b in it["boxes"]), n_hot_box_cov=cov)
        if (n + 1) % 200 == 0:
            P = [p for v in out.values() for p in v["panels"]]
            print("  %d / %d  %.0fs  面板 %d（hot %d、amb %d）  hot 框被面板涵蓋 %d / %d" % (
                n + 1, len(items), time.time() - t0, len(P), sum(p["hot"] for p in P), sum(p["amb"] for p in P),
                sum(v["n_hot_box_cov"] for v in out.values()), sum(v["n_hot_box"] for v in out.values())), flush=True)
            json.dump(out, open(os.path.join(HERE, "ext_panels.json"), "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(out, open(os.path.join(HERE, "ext_panels.json"), "w", encoding="utf-8"), ensure_ascii=False)
    P = [p for v in out.values() for p in v["panels"]]
    print("完成：%d 張、面板 %d（hot %d、amb %d）、hot 框被面板涵蓋 %d / %d" % (
        len(out), len(P), sum(p["hot"] for p in P), sum(p["amb"] for p in P),
        sum(v["n_hot_box_cov"] for v in out.values()), sum(v["n_hot_box"] for v in out.values())))


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(opts.get("threads", 12)), float(opts.get("conf", 0.25)))
