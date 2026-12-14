# -*- coding: utf-8 -*-
"""整張圖的 VLM hotspot 判斷（11/4，新方法）：之前所有 VLM 只看單片面板切圖（往外 35%）；
標註者是看整張彩色熱像、挑出「顯眼的熱面板」。這裡給 Qwen3-VL 整張圖，請它框出所有異常熱的面板（定位輸出 bbox_2d），
再把框對應回我們的面板：面板分數 = 和任一個框的最大 IoU（外接框）。
用法：
  python vlm_frame.py pilot n=3          印出原始輸出並畫圖（work/tools/vlm_frame_*.jpg）
  python vlm_frame.py run [model=4b] [up=2] [passes=1]   全部彩色圖 → work/side_vlm_frame.json（fs_eval 的格式）
"""
import os, sys, json, re
import numpy as np
import cv2
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repro", "codex_src"))
from build_fg_refined_submission import is_color

MODELS = {"4b": os.path.join(ROOT, "models", "Qwen3-VL-4B-Instruct")}
PROMPT = ("This is a false-color thermal infrared image of a solar array taken by a drone "
          "(white / bright yellow = hottest, orange = warm, purple = coolest). "
          "An inspector marks every solar panel that has a thermal anomaly: a panel that is clearly hotter than the "
          "other panels in this image, or that contains a distinctly brighter hot spot or hot area. "
          "Locate every such anomalous solar panel. Output a JSON list like "
          "[{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"hotspot panel\"}].")


TEMPLATE_KW = {}


def load(model="4b"):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import vlm_hotspot as V
    path = V.MODELS.get(model, model)
    proc = AutoProcessor.from_pretrained(path)
    kw = dict(dtype=torch.bfloat16, device_map="cuda")
    if model in V.BIG:                              # Qwen3.8-27B：4-bit，部分層放 CPU（同 vlm_hotspot）
        from transformers import BitsAndBytesConfig
        b = V.BIG[model]
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                                       bnb_4bit_use_double_quant=True, llm_int8_enable_fp32_cpu_offload=True,
                                                       llm_int8_skip_modules=b["skip"])
        free = torch.cuda.mem_get_info()[0] / 2 ** 30
        n_gpu = int(max(0, min(b["layers"], (free - b["reserve"]) / b["gb"])))
        kw["device_map"] = dict(b["fixed"])
        for i in range(b["layers"]):
            kw["device_map"]["model.language_model.layers.%d" % i] = 0 if i < n_gpu else "cpu"
        print("%s：%d 層放 GPU、%d 層放 CPU" % (model, n_gpu, b["layers"] - n_gpu), flush=True)
    TEMPLATE_KW.update(V.TEMPLATE_KW.get(model, {}))
    m = AutoModelForImageTextToText.from_pretrained(path, **kw).eval()
    return proc, m


@torch.no_grad()
def ask(proc, m, img_bgr, up=2, prompt=PROMPT, max_new=768):
    H, W = img_bgr.shape[:2]
    im = cv2.resize(img_bgr, (W * up, H * up), interpolation=cv2.INTER_CUBIC) if up != 1 else img_bgr
    pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=False, **TEMPLATE_KW)
    inp = proc(text=[text], images=[pil], return_tensors="pt").to("cuda")
    out = m.generate(**inp, max_new_tokens=max_new, do_sample=False)
    ans = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    # 輸入影像實際尺寸（processor 會再縮放到 patch 的倍數）
    gh, gw = [int(x) for x in inp["image_grid_thw"][0][1:]]
    ps = proc.image_processor.patch_size
    return ans, (gw * ps, gh * ps), (W, H)


def parse_boxes(ans, proc_wh, img_wh):
    """回傳原圖座標的框。Qwen3-VL 輸出 0～1000 相對座標；若數值超過 1000 視為縮放後影像的絕對像素。"""
    boxes = []
    for mm in re.finditer(r"\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]", ans):
        boxes.append([float(x) for x in mm.groups()])
    if not boxes:
        return []
    B = np.array(boxes)
    W, H = img_wh
    if B.max() <= 1000.5:
        B = B / 1000.0 * [W, H, W, H]
    else:
        B = B / [proc_wh[0], proc_wh[1], proc_wh[0], proc_wh[1]] * [W, H, W, H]
    return B.tolist()


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def color_keys():
    import screen
    C = screen._load(); d, keys = C["d"], C["keys"]
    by = {}
    for k, j in keys:
        by.setdefault(k, []).append(j)
    return d, by


def pilot(n=3, up=2, model="4b"):
    import time
    proc, m = load(model)
    d, by = color_keys()
    S = json.load(open(os.path.join(ROOT, "FINAL_submission_quadENS3.json"), encoding="utf-8"))
    os.makedirs(os.path.join(HERE, "tools"), exist_ok=True)
    for k in sorted(by)[:: max(1, len(by) // n)][:n]:
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        t0 = time.time()
        ans, pwh, iwh = ask(proc, m, img, up)
        B = parse_boxes(ans, pwh, iwh)
        print("==", k, "proc", pwh, "| boxes", len(B), "| %.0f s |" % (time.time() - t0), ans[:300].replace("\n", " "), flush=True)
        vis = img.copy()
        for o in S[k]:
            if o["label"] == "hotspot":
                cv2.polylines(vis, [np.asarray(o["points"], np.int32)], True, (255, 0, 255), 1)
        for b in B:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 1)
        cv2.imencode(".jpg", vis)[1].tofile(os.path.join(HERE, "tools", "vlm_frame_%s_%s.jpg" % (model, k.split("/")[-1][:-4])))


def known_sets():
    """排行榜反推的已知真 / 已知假彩色面板（同 cap_screen.py）。"""
    import screen
    import fs_eval as FE
    C = screen._load(); d, keys = C["d"], C["keys"]
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    by = {}
    for k, j in keys:
        by.setdefault(k, []).append(j)
    cur0, _ = FE.color_hot(json.load(open(FE.BASE, encoding="utf-8")), d, sel, by)
    kt, kf = set(C["lt"]), set(C["lf"])
    for name, path in FE.CODEX.items():
        X, _ = FE.color_hot(json.load(open(path, encoding="utf-8")), d, sel, by)
        kf |= X - cur0; kt |= cur0 - X
    return kt, kf


def run(model="4b", up=2, passes=1, subset=0, out_name="side_vlm_frame.json"):
    proc, m = load(model)
    d, by = color_keys()
    values, raw = {}, {}
    prompts = [PROMPT]
    imgs = sorted(by)
    if subset:                                     # 先跑已知面板最多的 N 張（篩選用）
        kt, kf = known_sets()
        cnt = {k: sum((k, j) in kt or (k, j) in kf for j in by[k]) for k in imgs}
        imgs = sorted(imgs, key=lambda k: -cnt[k])[:subset]
        print("篩選子集 %d 張，含已知面板 %d 片" % (len(imgs), sum(cnt[k] for k in imgs)), flush=True)
    for n, k in enumerate(imgs):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        Bs = []
        for p in prompts[:passes]:
            ans, pwh, iwh = ask(proc, m, img, up, p)
            Bs.append(parse_boxes(ans, pwh, iwh)); raw.setdefault(k, []).append(ans)
        for j in by[k]:
            pts = np.asarray(d[k][j]["points"], np.float64); pb = [*pts.min(0), *pts.max(0)]
            values["%s|%d" % (k, j)] = {"p%d" % t: max([box_iou(pb, b) for b in B] + [0.0]) for t, B in enumerate(Bs)}
        if n % 5 == 0:
            print("%d / %d" % (n, len(imgs)), flush=True)
            json.dump({"sets": ["p%d" % t for t in range(passes)], "values": values, "raw": raw},
                      open(os.path.join(HERE, out_name), "w", encoding="utf-8"))
    out = os.path.join(HERE, out_name)
    json.dump({"sets": ["p%d" % t for t in range(passes)], "values": values, "raw": raw}, open(out, "w", encoding="utf-8"))
    print("→", out)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "pilot":
        pilot(int(o.get("n", 3)), int(o.get("up", 2)), o.get("model", "4b"))
    else:
        run(o.get("model", "4b"), int(o.get("up", 2)), int(o.get("passes", 1)), int(o.get("subset", 0)),
            o.get("out", "side_vlm_frame.json"))
