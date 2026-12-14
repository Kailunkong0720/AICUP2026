# -*- coding: utf-8 -*-
"""產生 VLM LoRA 微調用的面板切圖（灰階 + 假彩色兩種版本）。

切法和 vlm_hotspot.crop_panel 相同（周圍帶鄰居、綠框標出目標面板），所以微調後的模型
可以直接用同一套推論程式。彩色版是先把整張灰階 IR 用測試集估出的熱像調色盤上色，再切圖。

取樣：每張圖的 hotspot 全部保留；正常面板每張最多取 NEG_PER_IMG 片（隨機），
      讓正負比例大約 1:4，並涵蓋近拍與遠拍密集場景。
輸出：vlm_ft/<id>_<j>_<g|c>.jpg 與 vlm_ft/labels.json [{file, id, group, label}]
用法：python vlm_ft_data.py
"""
import glob, json, os
import cv2
import numpy as np
from ir_color import colorize
from vlm_hotspot import crop_panel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IR = os.path.join(ROOT, "9_16_train_set", "train", "IR")
OUT = os.path.join(HERE, "vlm_ft")
NEG_PER_IMG = 2


def main():
    os.makedirs(OUT, exist_ok=True)
    groups = json.load(open(os.path.join(HERE, "groups.json")))
    rng = np.random.RandomState(0)
    rows = []
    for f in sorted(glob.glob(os.path.join(IR, "label", "*.json"))):
        i = os.path.splitext(os.path.basename(f))[0]
        shapes = [s for s in json.load(open(f, encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        pos = [j for j, s in enumerate(shapes) if s["label"] == "hotspot"]
        neg = [j for j, s in enumerate(shapes) if s["label"] != "hotspot"]
        neg = list(rng.choice(neg, min(len(neg), NEG_PER_IMG), replace=False)) if neg else []
        if not pos and not neg:
            continue
        gray = cv2.imdecode(np.fromfile(os.path.join(IR, "image", i + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
        color = colorize(gray, rng)
        for j in pos + neg:
            for tag, img in (("g", gray), ("c", color)):
                name = "%s_%d_%s.jpg" % (i, j, tag)
                crop_panel(img, shapes[j]["points"]).save(os.path.join(OUT, name), quality=95)
                rows.append({"file": name, "id": i, "group": groups[i], "label": int(j in pos), "kind": tag})
    json.dump(rows, open(os.path.join(OUT, "labels.json"), "w"), indent=0)
    n_pos = sum(r["label"] for r in rows)
    print("切圖 %d 張（hotspot %d、正常 %d；灰階和彩色各半）" % (len(rows), n_pos, len(rows) - n_pos))


if __name__ == "__main__":
    main()
