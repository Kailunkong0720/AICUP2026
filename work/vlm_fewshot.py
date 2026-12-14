# -*- coding: utf-8 -*-
"""Few-shot VLM 判斷彩色 hotspot（10/28）。

既有 VLM 分數都是零樣本（一張切圖 + 問 Yes / No）。這裡在同一段對話中先放 8 個「測試域」範例與答案，再問目標面板，
讓模型對齊本資料集彩色熱像的標註標準。範例只用我們自己的主版本排名（不用排行榜反推的面板）：
  正例 4 個：主版本 mix 前 150 名（不同畫面）
  負例 4 個：2 個 mix 第 2,500～5,000 名（看起來可能偏熱但沒選）、2 個第 9,000 名之後（明確正常）
每組範例由 seed 決定；評分範圍 = mix 前 1,800 名（含選片邊界與保護池 1,400），其餘不評。
輸出 side_vlm_fs.json：{"field": "vlm_fs", "sets": [seed...], "values": [[k, j, s_seed0, s_seed1, ...], ...]}
用法：python vlm_fewshot.py [model=8b] [seeds=0,1,2] [top=1800]
"""
import json, os, sys, random, time
import numpy as np
import torch
import vlm_hotspot as V

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
Q = V.PROMPT


def ranks():
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    sel = json.load(open(os.path.join(HERE, "preds_test_selTC_consq_best.json"), encoding="utf-8"))
    keys = [(k, j) for k, v in d.items() for j, o in enumerate(v) if o.get("color")]
    mix = np.array([sel[k][j]["mix"] for k, j in keys])
    order = np.argsort(-mix, kind="stable")
    return d, [keys[i] for i in order]          # 依主版本 mix 由高到低


def pick(ranked, lo, hi, n, rng, used_frames):
    pool = ranked[lo:hi]
    rng.shuffle(pool)
    out = []
    for k, j in pool:
        if k not in used_frames:
            out.append((k, j)); used_frames.add(k)
        if len(out) == n:
            break
    return out


def exemplars(ranked, seed):
    rng = random.Random(seed); used = set()
    pos = pick(list(ranked), 0, 150, 4, rng, used)
    neg = pick(list(ranked), 2500, 5000, 2, rng, used) + pick(list(ranked), 9000, len(ranked), 2, rng, used)
    ex = [(x, "Yes") for x in pos] + [(x, "No") for x in neg]
    rng.shuffle(ex)
    return ex


class FewShot(V.VLMScorer):
    def set_examples(self, imgs, answers):
        msgs = []
        for a in answers:
            msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": Q}]})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": a}]})
        msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": Q}]})
        # 和 VLMScorer 相同：會先「思考」的模型（q38）關掉思考、必要時加回答前綴
        self.text = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                  **V.TEMPLATE_KW.get(self.model_name, {})) + V.ANSWER_PREFIX.get(self.model_name, "")
        self.ex_imgs = imgs

    def wrap(self, images):
        # 每個樣本 = 8 張範例 + 1 張目標；Qwen3-VL processor 批次時接受「每個樣本一個清單」
        return [self.ex_imgs + [im] for im in images]


def main(model, seeds, top, lo=0):
    torch.cuda.set_per_process_memory_fraction(0.9)
    d, ranked = ranks()
    todo = ranked[lo:top]
    # 4B 的結果在 side_vlm_fs.json（已上傳實驗用，不覆蓋）；其他模型另存
    out_path = os.path.join(HERE, "side_vlm_fs.json" if model == "4b" else "side_vlm_fs_%s.json" % model)
    res = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {"field": "vlm_fs", "sets": [], "values": {}}
    if model in V.BIG:                     # 每題 9 張圖，視覺 token 多 → GPU 要多留空間（少放幾層語言層）
        V.BIG[model] = dict(V.BIG[model], reserve=float(os.environ.get("FS_RESERVE", 6.0)))
    scorer = FewShot(model=model)
    scorer.model_name = model
    scorer.bs = 4 if model == "4b" else 1
    cache = {}

    def crop(k, j):
        if k not in cache:
            cache.clear(); cache[k] = V.read(V.image_path(k))
        return V.crop_panel(cache[k], d[k][j]["points"])
    for s in seeds:
        if s in res["sets"]:
            continue
        ex = exemplars(ranked, s)
        scorer.set_examples([crop(k, j) for (k, j), _ in ex], [a for _, a in ex])
        print("seed %d 範例：%s" % (s, [(k.split("/")[-1][:-4], j, a) for (k, j), a in ex]), flush=True)
        t0 = time.time(); vals = []
        for b in range(0, len(todo), 64):
            chunk = todo[b:b + 64]
            vals += scorer.score([crop(k, j) for k, j in chunk])
            print("  %d / %d（%.0f 秒）" % (b + len(chunk), len(todo), time.time() - t0), flush=True)
        for (k, j), v in zip(todo, vals):
            res["values"].setdefault("%s|%d" % (k, j), {})[str(s)] = round(float(v), 4)
        res["sets"].append(s)
        res.setdefault("exemplars", {})[str(s)] = [[k, j, a] for (k, j), a in ex]
        json.dump(res, open(out_path, "w", encoding="utf-8"))
    print("wrote %s（seeds %s，%d 片）" % (os.path.basename(out_path), res["sets"], len(res["values"])))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("model", "4b"), [int(x) for x in o.get("seeds", "0,1,2").split(",")], int(o.get("top", 1800)), int(o.get("lo", 0)))
