# -*- coding: utf-8 -*-
"""11/18：放不進 16 GB 顯示卡的大 VLM（InternVL3.5-38B = InternViT-6B + Qwen3-32B）的載入方式。

transformers 的 bnb 4-bit + CPU offload 會把放 CPU 的層存成 32-bit：38B 約要 69 GB 記憶體，這台（63 GB）放不下。
這裡改成自己量化、全部 4-bit：
  - 每個 Linear（視覺塔 encoder、語言模型各層）讀 bf16 權重 → 搬上 GPU 量化成 NF4（雙重量化）；
  - 放得下的語言層留在 GPU；放不下的層把 4-bit 權重（每層約 0.25 GB）搬回記憶體（pinned），
    forward 前 hook 搬上 GPU、forward 後丟掉 GPU 那份（量化表 absmax、norm 很小，一直留在 GPU）；
  - 詞嵌入放 CPU（bf16），輸出層放 CPU（fp32；搭配 logits_to_keep=1 只算最後一個 token）。
記憶體約 15 GB、每次 forward 搬約 8～9 GB（批次大一點攤掉）。
用法：from stream4bit import load; model = load(r"D:\\AICUP_models\\InternVL3_5-38B-HF")
"""
import json, os, time
import torch
import torch.nn as nn
import bitsandbytes as bnb
from safetensors import safe_open

# checkpoint 是舊的命名（language_model.model.*），transformers 5 的模型是 model.language_model.*
RENAME = (("language_model.model.", "model.language_model."), ("language_model.lm_head.", "lm_head."),
          ("vision_tower.", "model.vision_tower."), ("multi_modal_projector.", "model.multi_modal_projector."))
QUANT = ("model.vision_tower.encoder.", "model.language_model.layers.")


class CPUEmbed(nn.Embedding):
    """詞嵌入放 CPU：輸入 id 搬到 CPU 查表，結果搬回原本的裝置。"""
    def forward(self, ids):
        return super().forward(ids.cpu()).to(ids.device)


class CPUHead(nn.Module):
    """輸出層放 CPU（fp32 算比較快），輸入搬過來、logits 搬回去。"""
    def __init__(self, w):
        super().__init__()
        self.weight = nn.Parameter(w.float(), requires_grad=False)
        self.out_features, self.in_features = w.shape

    def forward(self, x):
        return (x.detach().float().cpu() @ self.weight.T).to(x.device)


def _pre(mod, args):
    for m in mod._stream:
        m.weight.data = m._cpu.to("cuda", non_blocking=True)


def _post(mod, args, out):
    for m in mod._stream:
        m.weight.data = m._cpu


def avail_gb():
    """本程式還能用的顯示記憶體：min(裝置剩餘, 程式上限 − 已配置) + 快取裡沒用到的。"""
    free = torch.cuda.mem_get_info()[0]
    try:
        cap = torch.cuda.get_per_process_memory_fraction() * torch.cuda.mem_get_info()[1] - torch.cuda.memory_reserved()
        free = min(free, cap)
    except Exception:
        pass
    return (free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2 ** 30


def load(path, reserve_gb=4.0, log=print):
    """reserve_gb：留給運算（視覺塔 + 語言層的中間結果）的顯示記憶體。11/18 第一次用 2.5 GB、批次 16 → 顯示記憶體滿了、
    Windows 把約 3 GB 溢到系統記憶體（共用 GPU 記憶體），600 片跑了 20 分鐘還沒完 → 改 4 GB + 批次 8，
    並用 set_per_process_memory_fraction 禁止溢出（超過就 OOM，由 VLMScorer 拆半重試）。"""
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from transformers import AutoConfig, AutoModelForImageTextToText, GenerationConfig
    t0 = time.time()
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(max(0.5, (free - 0.6 * 2 ** 30) / total))
    log("GPU 可用 %.1f / %.1f GB → 本程式上限 %.1f GB（禁止溢到系統記憶體）" % (free / 2 ** 30, total / 2 ** 30, (free - 0.6 * 2 ** 30) / 2 ** 30))
    cfg = AutoConfig.from_pretrained(path)
    with init_empty_weights():
        model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
    try:
        model.generation_config = GenerationConfig.from_pretrained(path)
    except Exception:
        pass
    idx = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
    ck = {}
    for c in idx:
        m = c
        for a, b in RENAME:
            if c.startswith(a):
                m = b + c[len(a):]
                break
        ck[m] = c
    params = dict(model.named_parameters())
    miss = sorted(set(params) - set(ck)); extra = sorted(set(ck) - set(params))
    if miss or extra:
        raise RuntimeError("權重名稱對不上：缺 %s… 多 %s…" % (miss[:5], extra[:5]))
    files = {f: safe_open(os.path.join(path, f), framework="pt", device="cpu") for f in set(idx.values())}

    def T(name):
        c = ck[name]
        return files[idx[c]].get_tensor(c)

    lin = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.startswith(QUANT)]
    lin_set = set(lin)
    done = set()

    def quant(name):
        parent, child = name.rsplit(".", 1)
        par = model.get_submodule(parent)
        old = getattr(par, child)
        q = bnb.nn.Linear4bit(old.in_features, old.out_features, bias=old.bias is not None, compute_dtype=torch.bfloat16,
                              compress_statistics=True, quant_type="nf4", device="meta")
        q.weight = bnb.nn.Params4bit(T(name + ".weight").to(torch.bfloat16), requires_grad=False,
                                     compress_statistics=True, quant_type="nf4", module=q).to("cuda")
        if old.bias is not None:
            q.bias = nn.Parameter(T(name + ".bias").to(torch.bfloat16).cuda(), requires_grad=False)
        setattr(par, child, q)
        done.update({name + ".weight", name + ".bias"})
        return q

    def plain(name, device):
        set_module_tensor_to_device(model, name, device, value=T(name).to(torch.bfloat16))
        done.add(name)

    lm = model.model.language_model
    # 1) 詞嵌入（CPU bf16）、輸出層（CPU fp32）
    old = lm.embed_tokens
    lm.embed_tokens = CPUEmbed(old.num_embeddings, old.embedding_dim, padding_idx=old.padding_idx,
                               _weight=T("model.language_model.embed_tokens.weight").to(torch.bfloat16), _freeze=True)
    model.lm_head = CPUHead(T("lm_head.weight"))
    done.update({"model.language_model.embed_tokens.weight", "lm_head.weight"})
    # 2) 視覺塔（4-bit，GPU）、投影層與最後的 norm（bf16，GPU）
    for n in lin:
        if n.startswith("model.vision_tower."):
            quant(n)
    for n in list(params):
        if n not in done and not n.startswith("model.language_model.layers."):
            plain(n, "cuda")
    log("視覺塔 + 投影層載入完成（%.0f s），GPU 可用 %.1f GB" % (time.time() - t0, avail_gb()))
    # 3) 語言層：先放第 0 層量出每層大小，再決定幾層留 GPU
    L = len(lm.layers)
    n_gpu, n_stream = None, 0
    for i in range(L):
        pre = "model.language_model.layers.%d." % i
        before = torch.cuda.memory_allocated()
        qs = [quant(n) for n in lin if n.startswith(pre)]
        for n in params:
            if n.startswith(pre) and n not in done:
                plain(n, "cuda")
        if n_gpu is None:
            per = (torch.cuda.memory_allocated() - before) / 2 ** 30
            n_gpu = 1 + int(max(0, (avail_gb() - reserve_gb) / per))
            log("每層 4-bit 約 %.3f GB → %d 層留 GPU、%d 層存記憶體（算到才搬上 GPU）" % (per, min(n_gpu, L), max(0, L - n_gpu)))
        if i >= n_gpu:
            for q in qs:
                q._cpu = q.weight.data.to("cpu").pin_memory()
                q.weight.data = q._cpu
            layer = lm.layers[i]
            layer._stream = qs
            layer.register_forward_pre_hook(_pre)
            layer.register_forward_hook(_post)
            n_stream += 1
        if i % 8 == 7:
            torch.cuda.empty_cache()
            log("  語言層 %d / %d（%.0f s），GPU 可用 %.1f GB" % (i + 1, L, time.time() - t0, avail_gb()))
    left = sorted(set(params) - done - {n + ".bias" for n in lin_set} - {n + ".weight" for n in lin_set})
    if left:
        raise RuntimeError("還有權重沒載入：%s" % left[:5])
    # 4) buffer（旋轉位置編碼等）搬上 GPU；確認沒有留在 meta 的張量
    rot = lm.rotary_emb
    # init_empty_weights 下建的 inv_freq 可能在 meta → 在一般環境重建一份再搬上 GPU
    lm.rotary_emb = type(rot)(model.config.text_config).to("cuda")
    for mn, mod in model.named_modules():
        if isinstance(mod, (CPUEmbed, CPUHead)):
            continue
        for bn, b in list(mod.named_buffers(recurse=False)):
            if b.device.type != "cuda":
                if b.device.type == "meta":
                    raise RuntimeError("buffer 還在 meta：%s.%s" % (mn, bn))
                mod._buffers[bn] = b.to("cuda")
    bad = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if bad:
        raise RuntimeError("參數還在 meta：%s" % bad[:5])
    torch.cuda.empty_cache()
    log("38B 載入完成：%.0f s，%d 層搬運，GPU 可用 %.1f GB" % (time.time() - t0, n_stream, avail_gb()))
    return model.eval()
