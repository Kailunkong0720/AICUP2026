"""Extract frozen spatial AnyThermal DINOv2 patch tokens to D-only memmaps."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", __import__("os").path.join(__import__("codex_paths").CODEX, "cache", "hf"))

import numpy as np
import timm
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
CACHE = ROOT / "cache"
MODEL_PATH = CACHE / "hf" / "hub" / "models--theairlabcmu--AnyThermal" / "snapshots" / "76742480d895aa78754a705e3a798e565eb9ae14" / "model.safetensors"
GRAY_OUT = CACHE / "anythermal_pv_patch_tokens_gray_v1.npy"
COLOR_OUT = CACHE / "anythermal_pv_patch_tokens_color_v1.npy"
META_OUT = CACHE / "anythermal_pv_patch_tokens_v1.json"
PALETTE_CACHE = CACHE / "pv_color_panel_views_v1.npz"
BATCH = 48
INPUT_SIZE = (224, 154)
PATCH_COUNT = (INPUT_SIZE[0] // 14) * (INPUT_SIZE[1] // 14)
WIDTH = 768
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(1, 3, 1, 1)
sys.path.insert(0, str(WORK))
import hotspot_cls as H  # noqa: E402


def load_anythermal_dinov2():
    hf = load_file(str(MODEL_PATH), device="cpu")
    model = timm.create_model(
        "vit_base_patch14_dinov2", pretrained=False, num_classes=0,
        img_size=INPUT_SIZE,
    )
    state = {
        "cls_token": hf["embeddings.cls_token"],
        "patch_embed.proj.weight": hf["embeddings.patch_embeddings.projection.weight"],
        "patch_embed.proj.bias": hf["embeddings.patch_embeddings.projection.bias"],
    }
    position = hf["embeddings.position_embeddings"]
    cls_pos = position[:, :1]
    patch_pos = position[:, 1:].reshape(1, 37, 37, WIDTH).permute(0, 3, 1, 2)
    patch_pos = F.interpolate(patch_pos, size=(INPUT_SIZE[0] // 14, INPUT_SIZE[1] // 14),
                               mode="bicubic", align_corners=False)
    patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, PATCH_COUNT, WIDTH)
    state["pos_embed"] = torch.cat([cls_pos, patch_pos], dim=1)
    for layer in range(12):
        prefix = f"encoder.layer.{layer}."
        state[f"blocks.{layer}.attn.qkv.weight"] = torch.cat([
            hf[prefix + f"attention.attention.{part}.weight"]
            for part in ("query", "key", "value")
        ], dim=0)
        state[f"blocks.{layer}.attn.qkv.bias"] = torch.cat([
            hf[prefix + f"attention.attention.{part}.bias"]
            for part in ("query", "key", "value")
        ], dim=0)
        for target, source in (("norm1", "norm1"), ("norm2", "norm2")):
            state[f"blocks.{layer}.{target}.weight"] = hf[prefix + f"{source}.weight"]
            state[f"blocks.{layer}.{target}.bias"] = hf[prefix + f"{source}.bias"]
        for target, source in (("attn.proj", "attention.output.dense"),
                               ("mlp.fc1", "mlp.fc1"), ("mlp.fc2", "mlp.fc2")):
            state[f"blocks.{layer}.{target}.weight"] = hf[prefix + f"{source}.weight"]
            state[f"blocks.{layer}.{target}.bias"] = hf[prefix + f"{source}.bias"]
        state[f"blocks.{layer}.ls1.gamma"] = hf[prefix + "layer_scale1.lambda1"]
        state[f"blocks.{layer}.ls2.gamma"] = hf[prefix + "layer_scale2.lambda1"]
    state["norm.weight"] = hf["layernorm.weight"]
    state["norm.bias"] = hf["layernorm.bias"]
    model.load_state_dict(state, strict=True)
    return model.cuda().eval()


def extract_view(model, x: np.ndarray, output: Path, label: str) -> None:
    final_shape = (len(x), PATCH_COUNT, WIDTH)
    if output.is_file():
        existing = np.load(output, mmap_mode="r", allow_pickle=False)
        if existing.shape == final_shape and existing.dtype == np.float16:
            print(f"reuse {label} token cache: {output}", flush=True)
            return
    partial = output.with_name(output.stem + ".partial.npy")
    if partial.exists():
        partial.unlink()
    mmap = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=final_shape)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(x), BATCH):
            raw = torch.from_numpy(np.asarray(x[start:start+BATCH, 2], dtype=np.float32))
            xb = raw[:, None].repeat(1, 3, 1, 1).to("cuda", non_blocking=True)
            xb = F.interpolate(xb, size=INPUT_SIZE, mode="bilinear", align_corners=False)
            xb = (xb - MEAN) / STD
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                tokens = model.forward_features(xb).float()[:, 1:, :]
            if tokens.shape[1:] != (PATCH_COUNT, WIDTH):
                raise RuntimeError(f"unexpected {label} patch shape {tokens.shape}")
            mmap[start:start+len(raw)] = tokens.cpu().numpy().astype(np.float16)
            if start == 0 or (start // BATCH + 1) % 80 == 0 or start + BATCH >= len(x):
                print(f"{label} patches {min(start+BATCH,len(x))}/{len(x)}", flush=True)
    mmap.flush()
    del mmap
    partial.replace(output)
    print(f"saved {label} patch tokens: {output} shape={final_shape}", flush=True)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for DINOv2 patch extraction")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    torch.set_num_threads(8)
    H.set_crop(64, 96)
    H.set_margin(0)
    Xg, y, ids = H.load_dataset()
    color = np.load(PALETTE_CACHE, allow_pickle=False)
    Xc, yc, idc = color["X_color"], color["y"], color["ids"]
    if not np.array_equal(y.astype(np.uint8), yc) or not np.array_equal(ids.astype(str), idc.astype(str)):
        raise RuntimeError("gray and pseudo-color views are not exactly aligned")
    model = load_anythermal_dinov2()
    print(json.dumps({"stage": "model_loaded", "arch": "AnyThermal DINOv2-B/14",
                      "patches_per_panel": PATCH_COUNT, "rows": len(y)}), flush=True)
    extract_view(model, Xg, GRAY_OUT, "gray")
    extract_view(model, Xc, COLOR_OUT, "pseudo_color")
    del model
    torch.cuda.empty_cache()
    meta = {
        "model": "theairlabcmu/AnyThermal",
        "revision": "76742480d895aa78754a705e3a798e565eb9ae14",
        "license": "BSD-3-Clause-Clear",
        "architecture": "timm vit_base_patch14_dinov2 with mapped local HF checkpoint weights",
        "input": {"height": INPUT_SIZE[0], "width": INPUT_SIZE[1], "channels": "panel intensity channel replicated to RGB with DINO normalization"},
        "patch_grid": [INPUT_SIZE[0] // 14, INPUT_SIZE[1] // 14],
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "ids": ids.astype(str).tolist(),
        "labels": y.astype(np.uint8).tolist(),
        "gray_tokens": str(GRAY_OUT),
        "pseudo_color_tokens": str(COLOR_OUT),
    }
    META_OUT.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"saved metadata {META_OUT}", flush=True)


if __name__ == "__main__":
    main()
