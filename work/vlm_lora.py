# -*- coding: utf-8 -*-
"""用 LoRA 微調 Qwen3-VL-4B，判斷面板切圖是不是 hotspot（少樣本學習）。

訓練資料：vlm_ft_data.py 產生的切圖（灰階 + 假彩色），提問和推論時完全相同，
          只訓練第一個回答 token 是 Yes / No（取這兩個 token 的 logits 做二元交叉熵）。
LoRA：只加在語言模型的 attention 與 MLP 投影層（r=16），視覺編碼器不動。

用法：
  python vlm_lora.py train exclude=G02 name=noG02 [epochs=2] [lr=1e-4] [r=16]
      排除的組當驗證集：每 50 步印出 train loss / val loss / val AUC，保留 val loss 最低的權重，
      曲線存在 runs/vlm_lora_<name>/curve.json（看 overfitting / underfitting）
  python vlm_lora.py train name=all                  用全部資料訓練最終模型
  python vlm_lora.py eval group=G02 adapter=runs/vlm_lora_noG02
      在 G02 的所有面板（假彩色版）上比較：零樣本 VLM vs LoRA 後的 VLM（AUC、前 N 名命中率）
"""
import json, math, os, random, sys
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from vlm_hotspot import MODEL_ID, PROMPT, VLMScorer, crop_panel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, "vlm_ft")


@torch.no_grad()
def val_metrics(model, proc, text, no, yes, rows, bs=16):
    """驗證集的 loss 與 AUC（判斷 overfitting / underfitting 用）。"""
    from hotspot_cls import auc
    model.eval()
    ps, ls = [], []
    for b in range(0, len(rows), bs):
        batch = rows[b:b + bs]
        imgs = [Image.open(os.path.join(DATA, r["file"])).convert("RGB") for r in batch]
        inp = proc(text=[text] * len(batch), images=imgs, return_tensors="pt", padding=True).to("cuda")
        lg = model(**inp, logits_to_keep=1).logits[:, -1, [no, yes]].float()
        y = torch.tensor([r["label"] for r in batch], device="cuda")
        ls.append(torch.nn.functional.cross_entropy(lg, y, reduction="sum").item())
        ps += torch.softmax(lg, 1)[:, 1].cpu().tolist()
    model.train()
    y = np.array([r["label"] for r in rows])
    return sum(ls) / len(rows), auc(y, np.array(ps))


def train(name, exclude=(), epochs=2, bs=8, lr=1e-4, pos_weight=2.0, r=16, eval_every=50, max_steps=None):
    """exclude 的組不參與訓練，並當作驗證集：每 eval_every 步算一次驗證 loss / AUC，
    存下曲線（curve.json），並保留驗證 loss 最低的權重（early stopping 的效果）。
    max_steps：訓練到這一步就停。監控實驗顯示 lr=3e-5 時第 25～50 步最好，之後明顯 overfitting
    （train loss 降到 0.01、val loss 從 1.0 升到 3～5），所以全資料的最終模型用 max_steps=50。"""
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    all_rows = json.load(open(os.path.join(DATA, "labels.json")))
    rows = [r_ for r_ in all_rows if r_["group"] not in exclude]
    val = [r_ for r_ in all_rows if r_["group"] in exclude]
    if val:
        # 驗證集：全部 hotspot + 最多 600 張正常（固定抽樣），控制每次驗證的時間
        vp = [v for v in val if v["label"]]
        vn = [v for v in val if not v["label"]]
        vn = [vn[i] for i in np.random.RandomState(0).choice(len(vn), min(600, len(vn)), replace=False)]
        val = vp + vn
    print("訓練切圖 %d 張（hotspot %d），驗證 %d 張（hotspot %d），排除組 %s"
          % (len(rows), sum(r_["label"] for r_ in rows), len(val), sum(v["label"] for v in val), list(exclude)), flush=True)
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05,
                     target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    tok = proc.tokenizer
    yes, no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)

    # 正樣本加權抽樣（每個 epoch 抽和資料量一樣多的樣本）
    w = np.array([pos_weight if r["label"] else 1.0 for r in rows])
    steps_per_epoch = math.ceil(len(rows) / bs)
    total = steps_per_epoch * epochs if max_steps is None else max_steps
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 30) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    out = os.path.join(HERE, "runs", "vlm_lora_%s" % name)
    curve, best = [], (float("inf"), -1)
    if val:
        vl, va = val_metrics(model, proc, text, no, yes, val)
        curve.append({"step": 0, "train_loss": None, "val_loss": vl, "val_auc": va})
        print("step 0  val loss %.4f  val AUC %.4f（微調前）" % (vl, va), flush=True)
    model.train()
    step = 0
    for ep in range(epochs):
        idx = np.random.choice(len(rows), size=len(rows), p=w / w.sum())
        run = 0.0
        for b in range(0, len(idx), bs):
            if step >= total:
                break
            batch = [rows[i] for i in idx[b:b + bs]]
            imgs = [Image.open(os.path.join(DATA, r["file"])).convert("RGB") for r in batch]
            # 訓練時隨機左右翻轉
            imgs = [im.transpose(Image.FLIP_LEFT_RIGHT) if random.random() < 0.5 else im for im in imgs]
            inp = proc(text=[text] * len(batch), images=imgs, return_tensors="pt", padding=True).to("cuda")
            logits = model(**inp, logits_to_keep=1).logits[:, -1, [no, yes]].float()
            y = torch.tensor([r["label"] for r in batch], device="cuda")
            loss = torch.nn.functional.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            run = 0.9 * run + 0.1 * loss.item() if step else loss.item()
            step += 1
            if step % eval_every == 0:
                msg = "epoch %d step %d/%d train loss %.4f" % (ep + 1, step, total, run)
                pt = {"step": step, "train_loss": run}
                if val:
                    vl, va = val_metrics(model, proc, text, no, yes, val)
                    pt.update(val_loss=vl, val_auc=va)
                    msg += "  val loss %.4f  val AUC %.4f" % (vl, va)
                    if vl < best[0]:
                        best = (vl, step)
                        model.save_pretrained(out)      # 只保留驗證 loss 最低的權重
                        msg += "  *best"
                curve.append(pt)
                print(msg, flush=True)
    if not val:
        model.save_pretrained(out)
    else:
        print("驗證 loss 最低在 step %d（%.4f），已存這個時間點的權重" % (best[1], best[0]), flush=True)
    os.makedirs(out, exist_ok=True)
    json.dump(curve, open(os.path.join(out, "curve.json"), "w"), indent=1)
    print("saved", out)


def group_panels(group):
    """某組所有 IR 圖的標註面板，整張圖先上色（假彩色）再切圖。"""
    from ir_color import colorize
    groups = json.load(open(os.path.join(HERE, "groups.json")))
    ir = os.path.join(ROOT, "9_16_train_set", "train", "IR")
    rng = np.random.RandomState(1)
    imgs, ys = [], []
    for i in sorted(k for k, g in groups.items() if g == group):
        shapes = [s for s in json.load(open(os.path.join(ir, "label", i + ".json"), encoding="utf-8"))["shapes"]
                  if len(s["points"]) >= 3]
        gray = cv2.imdecode(np.fromfile(os.path.join(ir, "image", i + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
        color = colorize(gray, rng)
        for s in shapes:
            imgs.append(crop_panel(color, s["points"]))
            ys.append(int(s["label"] == "hotspot"))
    return imgs, np.array(ys)


def evaluate(group, adapter):
    from hotspot_cls import auc
    imgs, y = group_panels(group)
    print("%s（假彩色）：面板 %d、hotspot %d" % (group, len(y), y.sum()), flush=True)
    for tag, ad in (("零樣本 VLM", None), ("LoRA 後 VLM", adapter)):
        scorer = VLMScorer(ad)
        s = np.array(scorer.score(imgs))
        del scorer
        torch.cuda.empty_cache()
        n = y.sum()
        p1 = y[np.argsort(-s)[:n]].mean()
        p13 = y[np.argsort(-s)[:int(1.3 * n)]].sum() / n
        print("  %-10s AUC %.4f ｜ 前 %d 名命中率 %.3f ｜ 前 %d 名涵蓋 %.3f 的 hotspot"
              % (tag, auc(y, s), n, p1, int(1.3 * n), p13), flush=True)


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "train":
        train(opts.get("name", "all"), tuple(x for x in opts.get("exclude", "").split(",") if x),
              epochs=int(opts.get("epochs", 2)), lr=float(opts.get("lr", 1e-4)), r=int(opts.get("r", 16)),
              max_steps=int(opts["max_steps"]) if "max_steps" in opts else None)
    else:
        evaluate(opts.get("group", "G02"), opts["adapter"])
