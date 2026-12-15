# -*- coding: utf-8 -*-
"""用視覺語言模型（Qwen3-VL）判斷 IR 面板是否有熱斑，不需要任何標註。

每片面板連同周圍鄰居一起切出來，用綠框標出目標面板，問模型「有沒有熱斑」，
讀取第一個輸出 token 是 Yes / No 的機率，換算成 0~1 的 vlm 分數。

用法：
  python vlm_hotspot.py val  [src=gray|color] [n=600]   在 fold 0 驗證集（GT 面板）上算 AUC，和分類器比較
  python vlm_hotspot.py test <reclassify 後的預測檔>      幫測試集彩色 IR 面板加上 vlm 欄位，輸出 <檔名>_vlm.json
  python vlm_hotspot.py preds <reclassify 後的預測檔>     幫檔案中所有 IR 面板評分（驗證折用，配合 val_mix.py）
  python vlm_hotspot.py test <檔> pad=0.6 flip=1 field=vlm_b out=<檔>   TTA：換切法再評一次，寫到另一個欄位
  python vlm_hotspot.py test <檔> adapter=runs/vlm_lora_all field=vlm_ft out=<檔>   用 LoRA 微調後的模型評分
  python vlm_hotspot.py test <檔> model=8b field=vlm8 out=<檔>   用 Qwen3-VL-8B（4-bit）評分
  python vlm_hotspot.py test <檔> model=ivl field=vlmI out=<檔>  用 InternVL3.5-8B（4-bit，不同家族）評分
  python vlm_hotspot.py test <檔> prompt=2 field=vlm_q2 out=<檔>   換第二種問法（描述調色盤），prompt ensemble 用
  python vlm_hotspot.py test <檔> gray=1 field=gvlm out=<檔>      只評測試集的灰階 IR 面板
"""
import json, os, random, sys, time
import cv2
import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# 權重用 curl 下載到專案的 models/（huggingface_hub 的下載在這台機器上會卡住）
MODEL_ID = os.path.join(ROOT, "models", "Qwen3-VL-4B-Instruct")
PROMPT = ("This is a crop of a thermal infrared image of solar panels "
          "(brighter / yellow-white means hotter, darker / purple means cooler). "
          "Look at the single solar panel inside the green box. Does that panel contain a hotspot, "
          "i.e. a localized area that is clearly hotter than the rest of the panel and than the neighbouring panels? "
          "Answer with only Yes or No.")
# 第二種問法（prompt ensemble 用）：直接描述偽彩色熱像的調色盤，問「有沒有比面板其他地方白很多的點」
PROMPT2 = ("This is a false-color thermal camera image of solar panels: white and bright yellow are the hottest, "
           "orange is warm, purple and dark colors are the coolest. Focus only on the panel inside the green box. "
           "Is there a spot or small area on that panel that is distinctly whiter or brighter than the rest of the "
           "same panel, i.e. an abnormal hot spot? Answer with only Yes or No.")
# 第三種問法（10/19）：問「小而明顯的亮點」，並明確排除「整片都亮」（日照漸層）與暗的痕跡（接線盒、陰影）。
# 物理檢查顯示 VLM 選出的面板只有約 5 成是亮點，扣分的 VLM 更低。
PROMPT3 = ("This is a false-color thermal image crop of solar panels (white / bright yellow = hottest, purple = coolest). "
           "Look only at the single panel inside the green box. Does it contain a small, distinct spot that is clearly "
           "whiter / brighter than the rest of the same panel (a hot spot)? Answer No if the panel is just uniformly "
           "bright, or if it only has dark marks or shadows. Answer with only Yes or No.")
# 第四種問法（10/21）：排行榜證據顯示「局部小亮點」的面板在邊界上大多不是比賽的 hotspot（偵測器 / Gemma 掉分），
# 改問「整片面板（或其一大部分，例如 1/3 的電池串）比相鄰面板明顯偏熱」（二極體 / 電池串 / 整片異常型）
PROMPT4 = ("This is a false-color thermal image crop of solar panels (white / bright yellow = hottest, purple = coolest). "
           "Compare the single panel inside the green box with the neighbouring panels around it. Is the whole panel, "
           "or a large part of it such as one third of the panel or a full row of cells, clearly hotter than the "
           "neighbouring panels? Answer with only Yes or No.")
# 第五種問法：異常是否「和鄰居不同」（不限形狀），強調比較而非找亮點
PROMPT5 = ("This is a thermal infrared image crop of a solar array (brighter = hotter). The panel inside the green box "
           "should look the same as its neighbours if it works normally. Does this panel look thermally abnormal "
           "compared with the panels next to it? Answer with only Yes or No.")
PAD = 0.35      # 往外多切 35% 讓模型看到鄰居面板
LONG_SIDE = 336


VFLIP = False   # 上下翻轉 TTA（vflip=1）
# 切圖增強（enhance=span|clahe）：彩色測試圖整張色階拉在全部面板上，面板偏飽和偏白、局部溫差被壓縮。
#   span：切圖（目標面板 + 鄰居）內的亮度 1%～99.5% 重新拉到調色盤 30～240（像熱像儀手動調窄溫度範圍）
#   clahe：亮度做 CLAHE 局部對比增強後再上色
ENHANCE = ""


def enhance_crop(crop):
    from ir_color import colorize
    import ir_color
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if ENHANCE == "clahe":
        if ir_color._PALETTE is None:
            colorize(crop[:1, :1])             # 載入調色盤
        g2 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g)
        out = ir_color._PALETTE[g2]
        out[g <= 10] = 0
        return out

    class _R:
        v = [30.0, 240.0]

        def uniform(self, a, b):
            return self.v.pop(0)
    return colorize(crop, rng=_R())


def crop_panel(img_bgr, poly, pad=None, flip=False):
    """pad：往外多切的比例（預設 PAD）；flip：左右翻轉（測試時增強，TTA）；全域 VFLIP：上下翻轉；全域 ENHANCE：切圖增強。"""
    pad = PAD if pad is None else pad
    pts = np.asarray(poly, np.float32)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    w, h = x1 - x0, y1 - y0
    X0, Y0 = int(max(0, x0 - pad * w)), int(max(0, y0 - pad * h))
    X1, Y1 = int(min(img_bgr.shape[1], x1 + pad * w)), int(min(img_bgr.shape[0], y1 + pad * h))
    crop = img_bgr[Y0:Y1, X0:X1].copy()
    if ENHANCE:
        crop = enhance_crop(crop)
    s = LONG_SIDE / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(28, int(crop.shape[1] * s)), max(28, int(crop.shape[0] * s))),
                      interpolation=cv2.INTER_CUBIC)
    box = ((pts - [X0, Y0]) * s).astype(np.int32)
    cv2.polylines(crop, [box], True, (0, 255, 0), 2)
    if flip:
        crop = crop[:, ::-1].copy()
    if VFLIP:
        crop = crop[::-1].copy()
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


MODELS = {
    "4b": os.path.join(ROOT, "models", "Qwen3-VL-4B-Instruct"),
    "8b": os.path.join(ROOT, "models", "Qwen3-VL-8B-Instruct"),   # bf16 需 16.3 GB，放不進 16GB 顯示卡 -> 4-bit
    "ivl": os.path.join(ROOT, "models", "InternVL3_5-8B-HF"),     # 不同家族（OpenGVLab），4-bit
    "ivl14": os.path.join(ROOT, "models", "InternVL3_5-14B-HF"),  # 4-bit 約 9 GB
    "glm": os.path.join(ROOT, "models", "GLM-4.6V-Flash"),        # 智譜 GLM-V 家族（AIMv2 視覺編碼器），4-bit
    "mis": os.path.join(ROOT, "models", "Mistral-Small-3.2-24B-bnb4"),  # Mistral（Pixtral 編碼器），已是 4-bit
    "mimo": os.path.join(ROOT, "models", "MiMo-VL-7B-RL-2508"),   # 小米（Qwen2.5-VL 架構、自己的 RL 訓練），4-bit
    # Qwen3.8-27B（2026/8，和最好的 Qwen3-VL 同家族、大很多）：4-bit 約 13 GB，
    # 詞嵌入層和輸出層（各 248k×5120）放 CPU，其他放 GPU，才放得進 16 GB
    "q38": os.path.join(ROOT, "models", "Qwen3.8-27B"),
    # Gemma-4-31B（Google，2026/3，不同家族的強 VLM）：同樣 4-bit + 詞嵌入（和輸出層共用）放 CPU
    "g4": os.path.join(ROOT, "models", "gemma-4-31B-it"),
    # 11/17 InternVL3.5-38B（InternViT-6B + Qwen3-32B）：C 槽放不下 → D 槽；4-bit 後約 19 GB，放不進 16 GB →
    # 11/18 改用 stream4bit.py：全部 4-bit，放不下的語言層存記憶體、算到才搬上 GPU（transformers 的 CPU offload 要 32-bit、
    # 約 69 GB 記憶體放不下）；需要下棋專案的 GPU 訓練停掉，見 tools/run_ivl38.ps1
    "ivl38": __import__("ext_path").dev(r"D:\AICUP_models\InternVL3_5-38B-HF"),
}
# 大型模型（放不進 16 GB）：固定放置 + 語言層數 / 每層 4-bit 大約幾 GB / 視覺與運算預留 GB / 不量化的模組
BIG = {
    "q38": dict(fixed={"model.visual": 0, "model.language_model.embed_tokens": "cpu", "model.language_model.norm": 0,
                       "model.language_model.rotary_emb": 0, "lm_head": "cpu"},
                layers=64, gb=0.21, reserve=2.5, skip=["lm_head", "embed_tokens", "visual", "mtp"]),
    "g4": dict(fixed={"model.vision_tower": 0, "model.embed_vision": 0, "model.language_model.embed_tokens": "cpu",
                      "model.language_model.norm": 0, "model.language_model.rotary_emb": 0, "lm_head": "cpu"},
               layers=60, gb=0.27, reserve=3.0, skip=["lm_head", "embed_tokens", "vision_tower", "embed_vision"]),
    # 視覺塔（InternViT-6B）也 4-bit（約 3 GB），所以預留 5 GB
    "ivl38": dict(fixed={"model.vision_tower": 0, "model.multi_modal_projector": 0, "model.language_model.embed_tokens": "cpu",
                         "model.language_model.norm": 0, "model.language_model.rotary_emb": 0, "lm_head": "cpu"},
                  layers=64, gb=0.26, reserve=5.0, skip=["lm_head", "embed_tokens", "multi_modal_projector"]),
}
QUANT_4BIT = ("8b", "ivl", "ivl14", "glm", "mimo")
# 用 stream4bit.py 載入的模型（transformers 的 CPU offload 要 32-bit，記憶體放不下）
STREAM = ("ivl38",)
# 提問後面加的控制字（MiMo 用 /no_think 關掉推理）
PROMPT_SUFFIX = {"mimo": " /no_think"}
# 會先「思考」的模型：關掉思考，直接回答 Yes / No
TEMPLATE_KW = {"glm": {"enable_thinking": False}, "q38": {"enable_thinking": False}}
# GLM 的回答格式是「The answer is <|begin_of_box|>Yes<|end_of_box|>.」（vlm_probe.py 確認），
# 把前綴先放進提示，下一個 token 就是 Yes / No
ANSWER_PREFIX = {"glm": "The answer is <|begin_of_box|>", "mimo": "<think>\n</think>\n\n"}


class VLMScorer:
    def __init__(self, adapter=None, model="4b", prompt=PROMPT):
        """adapter：vlm_lora.py 訓練出的 LoRA 權重資料夾；None 時為原始（零樣本）模型。
        model：4b（bf16）或 8b（4-bit NF4 量化，約 5.5 GB）。prompt：提問文字（預設 PROMPT）。"""
        path = MODELS.get(model, model)
        self.proc = AutoProcessor.from_pretrained(path)
        self.proc.tokenizer.padding_side = "left"
        kw = dict(dtype=torch.bfloat16, device_map="cuda")
        if model in QUANT_4BIT:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        if model in STREAM:
            # 11/18：全部 4-bit、放不下的語言層存記憶體算到才搬上 GPU（stream4bit.py）
            from stream4bit import load as load_stream
            self.model = load_stream(path)
        elif model in BIG:
            from transformers import BitsAndBytesConfig
            b = BIG[model]
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True, llm_int8_enable_fp32_cpu_offload=True, llm_int8_skip_modules=b["skip"])
            # 依剩餘顯示記憶體決定幾層放 GPU，其餘放 CPU（會變慢）
            free = torch.cuda.mem_get_info()[0] / 2 ** 30
            n_gpu = int(max(0, min(b["layers"], (free - b["reserve"]) / b["gb"])))
            kw["device_map"] = dict(b["fixed"])
            for i in range(b["layers"]):
                kw["device_map"]["model.language_model.layers.%d" % i] = 0 if i < n_gpu else "cpu"
            print("%s：GPU 剩 %.1f GB → %d 層放 GPU、%d 層放 CPU" % (model, free, n_gpu, b["layers"] - n_gpu), flush=True)
        if model not in STREAM:
            self.model = AutoModelForImageTextToText.from_pretrained(path, **kw).eval()
        # 只算最後一個 token 的 logits（大型模型的輸出層在 CPU，整段 logits 很大）
        self.fwd_kw = {"logits_to_keep": 1} if model in BIG else {}
        # 大型模型顯示記憶體很緊，批次小一點；搬運式載入每次 forward 都要搬權重 → 批次大一點攤掉
        self.bs = 8 if model in STREAM else 4 if model in BIG else 16
        # Gemma 的 processor 批次時要求每個樣本的圖片包成一層清單：[[img], [img], ...]
        self.nest_images = model == "g4"
        # Gemma 非常有自信（機率幾乎都是 1.000 / 0.000），存機率會變成大量同分 → 改存 Yes − No 的 logit 差
        self.margin = model == "g4"
        # InternVL 預設會把圖切成多個 448 tile（每片面板約 7 個 tile、1800 個 token，慢 5 倍以上）；
        # 面板切圖本來就小，只用一個 tile
        self.proc_kw = {"crop_to_patches": False} if model.startswith("ivl") else {}
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).eval()
        tok = self.proc.tokenizer
        self.yes = [tok.encode(t, add_special_tokens=False)[0] for t in ("Yes", " Yes", "yes")]
        self.no = [tok.encode(t, add_special_tokens=False)[0] for t in ("No", " No", "no")]
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt + PROMPT_SUFFIX.get(model, "")}]}]
        self.text = self.proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=False,
                                                  **TEMPLATE_KW.get(model, {})) + ANSWER_PREFIX.get(model, "")

    def wrap(self, images):
        return [[im] for im in images] if self.nest_images else images

    @torch.no_grad()
    def score(self, images, bs=None):
        bs = bs or self.bs
        out = []
        for b in range(0, len(images), bs):
            out += self._score_batch(images[b:b + bs])
        return out

    def _score_batch(self, batch):
        # 大型模型顯示記憶體很緊：偶爾某一批（大面板 → 圖片 token 多）會 OOM（10/20 Gemma 第 1 輪就是這樣整輪白跑）
        # → 清掉快取、把這批拆成兩半重試，單張還 OOM 才真的放棄
        try:
            inp = self.proc(text=[self.text] * len(batch), images=self.wrap(batch), return_tensors="pt",
                            padding=True, **self.proc_kw).to("cuda")
            logits = self.model(**inp, **self.fwd_kw).logits[:, -1].float()
        except (torch.OutOfMemoryError, torch.AcceleratorError) as e:
            if "out of memory" not in str(e) or len(batch) == 1:
                raise
            inp = logits = None
            torch.cuda.empty_cache()
            print("    OOM（批次 %d）→ 拆半重試" % len(batch), flush=True)
            h = len(batch) // 2
            return self._score_batch(batch[:h]) + self._score_batch(batch[h:])
        y = torch.logsumexp(logits[:, self.yes], 1)
        n = torch.logsumexp(logits[:, self.no], 1)
        return ((y - n) if self.margin else torch.sigmoid(y - n)).cpu().tolist()


def read(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def run_val(src="gray", n=600, model="4b"):
    """fold 0 驗證集的 GT 面板：全部 hotspot + 隨機抽一般面板，算 AUC。model：要測的 VLM（例如 q38）。"""
    from hotspot_cls import auc
    ids = json.load(open(os.path.join(HERE, "folds.json")))["0"]
    items = []
    for i in ids:
        d = json.load(open(os.path.join(ROOT, "9_16_train_set", "train", "IR", "label", i + ".json"), encoding="utf-8"))
        for s in d["shapes"]:
            if len(s["points"]) >= 3:
                items.append((i, s["points"], int(s["label"] == "hotspot")))
    pos = [t for t in items if t[2]]
    neg = [t for t in items if not t[2]]
    random.Random(0).shuffle(neg)
    items = pos + neg[:max(0, n - len(pos))]
    scorer = VLMScorer(model=model)
    imgs = []
    for i, poly, _ in items:
        p = (os.path.join(HERE, "color_val", "IR", i + ".jpg") if src == "color"
             else os.path.join(ROOT, "9_16_train_set", "train", "IR", "image", i + ".jpg"))
        imgs.append(crop_panel(read(p), poly))
    s = np.array(scorer.score(imgs))
    y = np.array([t[2] for t in items])
    print("VLM on fold0 %s val：%d 片（hotspot %d），AUC %.4f" % (src, len(y), y.sum(), auc(y, s)))
    for t in (0.3, 0.5, 0.7, 0.9):
        tp = ((s >= t) & (y == 1)).sum()
        print("  vlm>=%.1f  TP %d FP %d FN %d" % (t, tp, ((s >= t) & (y == 0)).sum(), (y == 1).sum() - tp))
    # 存幾張切圖供目視檢查
    os.makedirs(os.path.join(HERE, "tools", "vlm_crops"), exist_ok=True)
    for k in list(range(3)) + list(range(len(pos), len(pos) + 3)):
        imgs[k].save(os.path.join(HERE, "tools", "vlm_crops", "%s_%d_y%d_s%.2f.jpg" % (src, k, y[k], s[k])))


def image_path(key):
    split = key.split("/")[0]
    base = "9_16_train_set" if split == "train" else "9_30_test_set"
    return os.path.join(ROOT, base, *key.split("/"))


TOPK_FIELDS = (("hot_cc", 1.5), ("an_knn", 1.5), ("vlm_avg", 1), ("vlm8_avg", 1), ("vlmI_avg3", 1))


def topk_filter(d, todo, k):
    """只保留目前主版本 ensemble 排名前 k 的彩色面板（最後只選 900 個，排名太後面的不可能被選上）；
    其餘面板分數設 0。大型模型（Qwen3.8-27B）用這個省 5 倍時間。"""
    from mix_scores import pct_rank
    w = np.array([x[1] for x in TOPK_FIELDS], float)
    R = np.stack([pct_rank(np.array([d[a][j][f] for a, j in todo])) for f, _ in TOPK_FIELDS])
    mix = (R * w[:, None]).sum(0) / w.sum()
    keep = set(np.argsort(-mix)[:k].tolist())
    return [t for i, t in enumerate(todo) if i in keep], [t for i, t in enumerate(todo) if i not in keep]


def run_test(path, all_ir=False, pad=None, flip=False, field="vlm", out=None, adapter=None, model="4b",
             prompt=PROMPT, gray_only=False, topk=None, topk_prev=None):
    """all_ir=True：替檔案裡所有 IR 面板評分（驗證集用）；否則只評彩色 IR 面板（測試集用）。
    pad / flip / field / out：TTA 用，不同切法的分數寫到不同欄位，out 可以和輸入同檔（原地加欄位）。
    adapter：用 LoRA 微調後的模型評分。model：4b / 8b。prompt：提問文字。"""
    d = json.load(open(os.path.join(HERE, path), encoding="utf-8"))
    scorer = VLMScorer(adapter, model, prompt)
    if gray_only:
        # 測試集灰階 IR 面板（有 hot 欄位、但不是偽彩色）
        todo = [(k, j) for k, v in d.items() for j, o in enumerate(v)
                if "/IR/" in k and "hot" in o and not o.get("color")]
    else:
        todo = [(k, j) for k, v in d.items() for j, o in enumerate(v)
                if (all_ir and "/IR/" in k) or o.get("color")]
    # 範圍外（topk 沒評）的面板填最小值。存 logit 差的模型（Gemma）分數可以是負的 → 不能填 0，
    # 否則 1 萬多片沒評的面板會排在「模型說 No」的面板前面
    fill = -100.0 if scorer.margin else 0.0
    new = {}
    if topk:
        full = list(todo)
        todo, rest = topk_filter(d, full, topk)
        for k, j in rest:
            new[(k, j)] = fill
        if topk_prev:
            # 擴大評分範圍：前 topk_prev 名之前已經評過（排名用同一份完整清單算），這次只評 (topk_prev, topk] 這段
            done = set(topk_filter(d, full, topk_prev)[0])
            todo = [t for t in todo if t not in done]
    # 進度檔：每 512 片存一次，中斷（OOM 等）後重跑同一個指令會從斷點接著跑
    part = os.path.join(HERE, "vlm_part_%s.json" % field)
    if os.path.exists(part):
        saved = json.load(open(part, encoding="utf-8"))
        for key, s in saved.items():
            k, j = key.rsplit("|", 1)
            new[(k, int(j))] = s
        print("接續進度檔 %s：已有 %d 片" % (os.path.basename(part), len(saved)), flush=True)
    todo_set = set(todo)
    todo_left = [t for t in todo if t not in new]
    print("彩色 IR 面板 %d 片（這次要評 %d 片）" % (len(todo), len(todo_left)), flush=True)
    last_key, img = None, None
    CH = 512
    for c in range(0, len(todo_left), CH):
        chunk = todo_left[c:c + CH]
        imgs = []
        for k, j in chunk:
            if k != last_key:
                img, last_key = read(image_path(k)), k
            imgs.append(crop_panel(img, d[k][j]["points"], pad, flip))
        for (k, j), s in zip(chunk, scorer.score(imgs)):
            new[(k, j)] = round(s, 4)
        json.dump({"%s|%d" % t: s for t, s in new.items() if t in todo_set}, open(part, "w", encoding="utf-8"))
        print("  %d / %d" % (len(todo) - len(todo_left) + min(c + CH, len(todo_left)), len(todo)), flush=True)
    out = out or path.replace(".json", "_vlm.json")
    # 寫出前重新讀一次輸出檔，只加上自己的欄位（跑的這 1～2 小時內其他程式可能寫過別的欄位）
    out_path = os.path.join(HERE, out)
    if os.path.exists(out_path):
        d = json.load(open(out_path, encoding="utf-8"))
    for (k, j), s in new.items():
        d[k][j][field] = s
    tmp = out_path + ".tmp"
    json.dump(d, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    for _ in range(30):
        try:
            os.replace(tmp, out_path)
            break
        except PermissionError:          # 別的程式剛好在讀 → 等一下再換
            time.sleep(2)
    else:
        raise RuntimeError("無法覆寫 %s（暫存檔留在 %s）" % (out_path, tmp))
    os.remove(part)
    print("wrote", out)


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    if "long" in opts:
        # 切圖放大到更長邊（例如 672）：VLM 看到更多 token，較容易看清楚小熱斑
        LONG_SIDE = int(opts["long"])
    if opts.get("enhance"):
        ENHANCE = opts["enhance"]
    if opts.get("vflip") == "1":
        VFLIP = True
    if sys.argv[1] == "val":
        run_val(opts.get("src", "gray"), int(opts.get("n", 600)), opts.get("model", "4b"))
    elif sys.argv[1] == "preds":
        run_test(sys.argv[2], all_ir=True)
    else:
        run_test(sys.argv[2], pad=float(opts["pad"]) if "pad" in opts else None,
                 flip=opts.get("flip") == "1", field=opts.get("field", "vlm"), out=opts.get("out"),
                 adapter=opts.get("adapter"), model=opts.get("model", "4b"),
                 prompt={"2": PROMPT2, "3": PROMPT3, "4": PROMPT4, "5": PROMPT5}.get(opts.get("prompt"), PROMPT),
                 gray_only=opts.get("gray") == "1",
                 topk=int(opts["topk"]) if "topk" in opts else None,
                 topk_prev=int(opts["topk_prev"]) if "topk_prev" in opts else None)
