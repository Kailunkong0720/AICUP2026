"""Qualitative Grad-CAM++ audit on held-out CAFormer panel predictions.

Only generates explanations for selected held-out true/false positives and
false negatives. It does not change model weights or submission predictions.
All outputs stay in D:\\codextaiyang; the AIDEA source tree is read-only.
"""
import json, sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
OUT = ROOT / "results" / "gradcampp_caformer_oof"
ARCH = "timm:caformer_s18.sail_in22k_ft_in1k"
RATE = 900 / 16377
FOLDS = ("1", "2")
EPOCH = 12

OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WORK))
import hotspot_cls as H
sys.path.insert(0, str(ROOT / "src"))
import train_pv_palette_dg as palette


def gradcampp(model, layer, image):
    saved = {}
    handle = layer.register_forward_hook(lambda _m, _i, out: saved.__setitem__("acts", out))
    model.zero_grad(set_to_none=True)
    x = torch.from_numpy(np.asarray(image, dtype=np.float32)[None]).to("cuda")
    logits = model(x).reshape(-1)
    acts = saved["acts"]
    grads = torch.autograd.grad(logits[0], acts, retain_graph=False)[0]
    grads2, grads3 = grads.square(), grads.pow(3)
    denom = 2 * grads2 + (acts * grads3).sum(dim=(2, 3), keepdim=True)
    alpha = grads2 / (denom + 1e-7)
    weights = (alpha * torch.relu(grads)).sum(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().float().cpu().numpy()
    cam -= cam.min()
    cam /= max(float(cam.max()), 1e-8)
    probability = float(torch.sigmoid(logits[0]).detach().cpu())
    handle.remove()
    return cam, probability


def predict(model, X):
    scores = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(X), 256):
            x = torch.from_numpy(np.asarray(X[start:start+256], dtype=np.float32)).to("cuda")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                scores.append(torch.sigmoid(model(x).reshape(-1).float()).cpu().numpy())
    return np.concatenate(scores)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    H.set_crop(64, 96)
    H.set_margin(0)
    Xg, y, ids = H.load_dataset()
    Xc, yc, idc = palette.load_color_views()
    y, ids = y.astype(np.uint8), ids.astype(str)
    if not (np.array_equal(y, yc.astype(np.uint8)) and np.array_equal(ids, idc.astype(str))):
        raise RuntimeError("gray/pseudo-color row alignment mismatch")
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    fold_id = np.full(len(y), 255, np.uint8)
    for f, image_ids in foldmap.items():
        fold_id[np.isin(ids, image_ids)] = int(f)

    rows = []
    for fold in FOLDS:
        valid = np.flatnonzero(fold_id == int(fold))
        model = H.build_model(ARCH).to("cuda")
        ckpt = ROOT / "models" / "pv_caformer_dg_cv" / f"caformer_s18_f{fold}_s23_e{EPOCH}.pt"
        model.load_state_dict(torch.load(ckpt, map_location="cuda", weights_only=True))
        scores = predict(model, Xc[valid])
        labels = y[valid]
        quota = max(1, round(len(valid) * RATE))
        selected = np.argsort(-scores, kind="stable")[:quota]
        chosen_local = set(selected[labels[selected] == 1][:4].tolist())
        fp = [j for j in selected if labels[j] == 0][:4]
        chosen_local.update(fp)
        fn = [j for j in np.argsort(-scores, kind="stable") if labels[j] == 1 and j not in selected][:4]
        chosen_local.update(fn)
        chosen_local = sorted(chosen_local)

        layer = model.stages[-2]
        image_rows = []
        for row_i, local_i in enumerate(chosen_local):
            global_i = int(valid[local_i])
            truth, score = int(y[global_i]), float(scores[local_i])
            order = "TP" if truth and local_i in selected else "FN" if truth else "FP"
            panels = []
            for view_name, X in (("Gray", Xg), ("Pseudo-color", Xc)):
                cam, prob = gradcampp(model, layer, X[global_i])
                # Channel 3 is the luminance crop; maps are coarse at 6x4 before interpolation.
                base = np.asarray(X[global_i, 2], np.float32)
                base = np.clip((base - np.percentile(base, 2)) / max(np.percentile(base, 98)-np.percentile(base, 2), 1e-5), 0, 1)
                base_u8 = (base * 255).astype(np.uint8)
                base_bgr = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2BGR)
                heat_bgr = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
                overlay = cv2.addWeighted(base_bgr, 0.58, heat_bgr, 0.42, 0)
                overlay = cv2.resize(overlay, (192, 288), interpolation=cv2.INTER_NEAREST)
                cv2.putText(overlay, f"{view_name} p={prob:.3f}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1, cv2.LINE_AA)
                panels.append(overlay)
            label_panel = np.full((288, 192, 3), 245, np.uint8)
            for line_i, line in enumerate((order, f"truth={truth}", f"rank={score:.4f}", str(ids[global_i]))):
                cv2.putText(label_panel, line, (5, 28 + line_i*32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30,30,30), 1, cv2.LINE_AA)
            image_rows.append(np.hstack(panels + [label_panel]))
            rows.append({"fold": fold, "index": global_i, "image_id": str(ids[global_i]), "truth": truth,
                         "score_color": score, "case": order})
        title = np.full((42, 576, 3), 250, np.uint8)
        cv2.putText(title, f"CAFormer-S18 fold {fold}, epoch {EPOCH}: held-out Grad-CAM++", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (25,25,25), 1, cv2.LINE_AA)
        cv2.imwrite(str(OUT / f"fold{fold}_heldout_cases.png"), np.vstack([title] + image_rows))
        del model
        torch.cuda.empty_cache()
    (OUT / "case_index.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "cases": len(rows), "method": "Grad-CAM++ on CAFormer-S18 stage[-2]",
                      "note": "Qualitative only; feature maps are 6x4 and explanations do not establish causality or accuracy gains."}, ensure_ascii=False))


if __name__ == "__main__":
    main()
