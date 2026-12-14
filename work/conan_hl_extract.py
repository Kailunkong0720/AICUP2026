# -*- coding: utf-8 -*-
"""conan-gpu 12/01：HuggingFace Hlimaaa/Solar-Panel-Thermal-Drone-UAV-Images（Apache-2.0；印度 3 座 50 MW，DJI Zenmuse XT2 640×512）
→ YOLO 格式局部 hotspot 資料（給 fork-2 合併訓練；也可走 conan_pv_panels.py 做面板層級）。
每個 LabelMe JSON：影像 = JSON 內嵌的 imageData（相機偽彩色 JPEG；全部都有），標註 = F1 矩形 → class 0 hotspot。
群組 = 電廠 + 飛行資料夾（Plot_16_50MW/Day4/Plot_16.15 → "P16_Day4_Plot_16.15"），切分時同群組不可跨 train / val。
輸出 D:\\AICUP_ext\\Hlimaaa_India\\yolo\\{images,labels}\\<群組>__<檔名>.jpg/.txt、groups.json（{群組: [檔名]}）、data.yaml
用法：python conan_hl_extract.py [zips=Plot_16_50MW.zip,...]
"""
import base64, collections, json, os, sys, zipfile
import numpy as np
import cv2

ROOT = __import__("ext_path").dev(r"D:\AICUP_ext\Hlimaaa_India")
OUT = os.path.join(ROOT, "yolo")


def main(zips):
    os.makedirs(os.path.join(OUT, "images"), exist_ok=True); os.makedirs(os.path.join(OUT, "labels"), exist_ok=True)
    gpath = os.path.join(OUT, "groups.json")
    groups = json.load(open(gpath)) if os.path.exists(gpath) else {}
    for zn in zips:
        z = zipfile.ZipFile(os.path.join(ROOT, zn)); plot = zn.split("_")[1]
        js = [x for x in z.namelist() if x.endswith(".json")]; nb = 0; ne = 0
        for j in js:
            d = json.loads(z.read(j))
            if not d.get("imageData"):
                continue
            parts = j.split("/"); g = "P%s_%s" % (plot, "_".join(parts[-4:-2]))
            stem = "%s__%s" % (g, os.path.splitext(parts[-1])[0])
            img = cv2.imdecode(np.frombuffer(base64.b64decode(d["imageData"]), np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(os.path.join(OUT, "images", stem + ".jpg"))
            lines = []
            for s in d["shapes"]:
                if s.get("label") != "F1" or len(s["points"]) < 2:
                    continue
                (x0, y0), (x1, y1) = np.min(s["points"], 0), np.max(s["points"], 0)
                x0, x1 = max(0, x0), min(w, x1); y0, y1 = max(0, y0), min(h, y1)
                if x1 - x0 < 1 or y1 - y0 < 1:
                    continue
                lines.append("0 %.6f %.6f %.6f %.6f" % ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h))
            open(os.path.join(OUT, "labels", stem + ".txt"), "w").write("\n".join(lines))
            groups.setdefault(g, []).append(stem); nb += len(lines); ne += 1
        print("%s：影像 %d、熱點框 %d" % (zn, ne, nb), flush=True)
    json.dump(groups, open(gpath, "w"), indent=0)
    open(os.path.join(OUT, "data.yaml"), "w").write("path: %s\ntrain: images\nval: images\nnames:\n  0: hotspot\n" % OUT.replace("\\", "/"))
    print("→ %s：群組 %d、影像 %d" % (OUT, len(groups), sum(len(v) for v in groups.values())), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("zips", "Plot_16_50MW.zip").split(","))
