"""Extract frozen M-SpecGene thermal ViT-B features for a PV group-CV screen.

The public checkpoint stores MMEngine training metadata alongside tensor
weights. This loader uses PyTorch's weights-only unpickler and allowlists only
the inert HistoryBuffer metadata class plus NumPy array reconstruction types.
No checkpoint code is executed and no source-tree data is written.
"""
from __future__ import annotations

import builtins
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import timm


ROOT = Path(__import__("codex_paths").CODEX)
CHECKPOINT = ROOT / "cache" / "m_specgene_vitb.pth"
INPUT_CACHE = ROOT / "cache" / "pv_color_panel_views_v1.npz"
OUTPUT = ROOT / "cache" / "m_specgene_pv_panel_features_v1.npz"
META = ROOT / "results" / "m_specgene_pv_feature_extraction.json"
MODEL_NAME = "vit_base_patch16_224.mae"
IMAGE_SIZE = (224, 144)  # retain the 96x64 panel-crop aspect ratio
BATCH = 48


class HistoryBuffer:
    """Inert placeholder for discarded MMEngine metadata during safe loading."""
    min = max = current = mean = None

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __getattr__(self, name):
        return None


def safe_load_checkpoint(path: Path):
    safe_items = [
        (HistoryBuffer, "mmengine.logging.history_buffer.HistoryBuffer"),
        builtins.getattr,
        np.ndarray,
        np.dtype,
        (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
    ]
    safe_items.extend(type(np.dtype(dtype)) for dtype in
                      (np.float64, np.float32, np.int64, np.int32, np.uint8, np.bool_))
    # The official checkpoint is a data artifact; use weights_only so its
    # pickle cannot run unrestricted Python code.
    with torch.serialization.safe_globals(safe_items):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def build_frozen_model():
    checkpoint = safe_load_checkpoint(CHECKPOINT)
    state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0,
                              dynamic_img_size=True)
    target = model.state_dict()
    encoder = {}
    for source_key, value in state.items():
        key = source_key
        if key.startswith("module."):
            key = key[len("module."):]
        if key.startswith("backbone."):
            key = key[len("backbone."):]
        else:
            continue
        key = key.replace("patch_embed.projection.", "patch_embed.proj.")
        key = key.replace(".ffn.layers.0.0.", ".mlp.fc1.")
        key = key.replace(".ffn.layers.1.", ".mlp.fc2.")
        if key.startswith("layers."):
            key = "blocks." + key[len("layers."):]
        key = key.replace(".ln1.", ".norm1.").replace(".ln2.", ".norm2.")
        if key.startswith("ln1."):
            key = "norm." + key[len("ln1."):]
        if key in target and isinstance(value, torch.Tensor) and value.shape == target[key].shape:
            encoder[key] = value
    if "pos_embed" not in encoder or "patch_embed.proj.weight" not in encoder:
        raise RuntimeError("M-SpecGene checkpoint does not contain the expected ViT-B encoder")
    incompatible = model.load_state_dict(encoder, strict=False)
    allowed_missing_prefixes = ("head.", "fc_norm.")
    missing = [k for k in incompatible.missing_keys
               if not k.startswith(allowed_missing_prefixes)]
    if missing:
        raise RuntimeError(f"unexpected missing ViT weights ({len(missing)}): {missing[:8]}")
    del checkpoint, state
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval().cuda()
    summary = {
        "checkpoint": str(CHECKPOINT),
        "model": MODEL_NAME,
        "loaded_encoder_tensors": len(encoder),
        "expected_model_tensors": len(target),
        "missing_model_tensors": incompatible.missing_keys,
        "unexpected_loaded_tensors": incompatible.unexpected_keys,
        "safe_pickle_load": True,
    }
    return model, summary


def extract(model, X: np.ndarray) -> np.ndarray:
    n = len(X)
    features = np.empty((n, 768), dtype=np.float32)
    mean = torch.tensor([123.675, 116.28, 103.53], device="cuda")[None, :, None, None]
    std = torch.tensor([58.395, 57.12, 57.375], device="cuda")[None, :, None, None]
    with torch.inference_mode():
        for start in range(0, n, BATCH):
            # Channel 2 is the unscaled thermal intensity in [0,1]. The MMP
            # config uses ImageNet preprocessing on repeated grayscale IR.
            thermal = torch.from_numpy(np.asarray(X[start:start+BATCH, 2], dtype=np.float32))
            xb = thermal[:, None].repeat(1, 3, 1, 1).to("cuda")
            xb = F.interpolate(xb, size=IMAGE_SIZE, mode="bicubic", align_corners=False)
            xb = (xb * 255.0 - mean) / std
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                tokens = model.forward_features(xb)
            if tokens.ndim != 3 or tokens.shape[-1] != 768:
                raise RuntimeError(f"expected ViT token features, got {tuple(tokens.shape)}")
            # Use the spatial encoder features used by downstream ViTDet;
            # globally average patches to keep the downstream ranker simple.
            pooled = tokens[:, 1:].float().mean(dim=1)
            pooled = F.normalize(pooled, dim=1)
            features[start:start+len(thermal)] = pooled.cpu().numpy()
            if start == 0 or start + BATCH >= n or start % (BATCH * 50) == 0:
                print(json.dumps({"stage": "features", "rows_done": min(start+BATCH, n),
                                  "rows_total": n}, ensure_ascii=False), flush=True)
    return features


def main() -> None:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    cache = np.load(INPUT_CACHE, allow_pickle=False)
    X = cache["X_color"]
    y = cache["y"].astype(np.uint8)
    ids = cache["ids"].astype(str)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for feature extraction")
    model, summary = build_frozen_model()
    summary.update({"input_rows": int(len(X)), "input_crop": list(X.shape[1:]),
                    "preprocessing": "thermal intensity channel repeated to RGB; MMP ImageNet mean/std; aspect-preserving 224x144 resize",
                    "feature": "L2-normalized mean of final M-SpecGene patch tokens"})
    features = extract(model, X)
    np.savez_compressed(OUTPUT, features=features, y=y, ids=ids)
    META.write_text(json.dumps({**summary, "output": str(OUTPUT),
                                "feature_shape": list(features.shape)},
                               ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**summary, "output": str(OUTPUT),
                      "feature_shape": list(features.shape)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
