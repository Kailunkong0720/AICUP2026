"""Fair OOF comparison of palette-aware training at the test hotspot quota.

All source data/models are read-only under C:\\AICUP_太陽面板; outputs go to D:.
"""
import os
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import json
import sys
from pathlib import Path

import numpy as np
import torch

SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
OUT = Path(__import__("codex_paths").CODEX)
CACHE = OUT / "cache" / "pv_color_panel_views_v1.npz"
MODELS = OUT / "models" / "pv_palette_dg"
FT_MODELS = OUT / "models" / "pv_palette_ft"
RESULTS = OUT / "results"
sys.path.insert(0, str(WORK))
import hotspot_cls as H

ARCH = "timm:convnext_tiny.fb_in22k_ft_in1k"
TEST_HOTSPOT_RATE = 900 / 16377
FOLDS = ("0", "1", "2")
CLAUDE_TAGS = ("sw_lr1aug", "sw_cslr1", "sw_lr1augc", "sw_lr1augz", "sw_lr1augs")
FT_TAGS = ("sw_lr1aug", "sw_cslr1")


def predict(model, X, batch=384):
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(X), batch):
            xb = torch.from_numpy(np.asarray(X[start:start + batch], dtype=np.float32)).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(xb).squeeze(1)
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def rank01(x):
    x = np.asarray(x)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def metrics(y, score, fraction=TEST_HOTSPOT_RATE):
    y = np.asarray(y, dtype=np.int32)
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(-score, kind="stable")
    k = max(1, min(len(y), int(round(len(y) * fraction))))
    tp = int(y[order[:k]].sum())
    positives = int(y.sum())
    precision = tp / k
    recall = tp / max(positives, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    sorted_y = y[order]
    prec_curve = np.cumsum(sorted_y) / np.arange(1, len(y) + 1)
    ap = float((prec_curve * sorted_y).sum() / max(positives, 1))
    return {"n": int(len(y)), "positives": positives, "quota_k": k,
            "precision_at_quota": float(precision), "recall_at_quota": float(recall),
            "f1_at_quota": float(f1), "average_precision": ap}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this evaluation")
    Xg, y, ids = H.load_dataset()
    d = np.load(CACHE, allow_pickle=False)
    Xc, yc, idc = d["X_color"], d["y"], d["ids"]
    if not np.array_equal(y.astype(np.uint8), yc) or not np.array_equal(ids.astype(str), idc.astype(str)):
        raise RuntimeError("gray and pseudo-color views do not align")
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    pooled_y, pooled_new, pooled_ft, pooled_claude = [], [], {tag: [] for tag in FT_TAGS}, []
    fold_results = []

    for fold in FOLDS:
        val = np.isin(ids, foldmap[fold])
        ix = np.flatnonzero(val)
        if not int(y[ix].sum()):
            continue
        H.set_crop(64, 96)
        H.set_margin(0)
        new_model = H.build_model(ARCH).cuda().eval()
        checkpoint = MODELS / f"pv_palette_dg_f{fold}_s23_bestap.pt"
        new_model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        new_score = predict(new_model, Xc[ix])
        del new_model
        torch.cuda.empty_cache()

        ft_scores = {}
        for tag in FT_TAGS:
            suffix = f"_{tag}" if tag != "sw_lr1aug" else ""
            ft_checkpoint = FT_MODELS / f"pv_palette_ft{suffix}_f{fold}_s0.pt"
            if not ft_checkpoint.is_file():
                continue
            H.set_crop(64, 96)
            H.set_margin(0)
            ft_model = H.load_classifier(f"of{fold}_{tag}_s0")
            ft_model.load_state_dict(torch.load(ft_checkpoint, map_location="cpu", weights_only=True))
            ft_scores[tag] = predict(ft_model, Xc[ix])
            del ft_model
            torch.cuda.empty_cache()

        baseline_scores, baseline_names = [], []
        for tag in CLAUDE_TAGS:
            for seed in (0, 1):
                name = f"of{fold}_{tag}_s{seed}"
                weight = WORK / "runs" / f"hotspot_cls_{name}.pt"
                if not weight.is_file():
                    continue
                H.set_crop(64, 96)
                H.set_margin(0)
                model = H.load_classifier(name)
                baseline_scores.append(predict(model, Xc[ix]))
                baseline_names.append(name)
                del model
                torch.cuda.empty_cache()
        if not baseline_scores:
            raise FileNotFoundError(f"No Claude OOF models found for fold {fold}")
        base_rank = np.mean([rank01(p) for p in baseline_scores], axis=0)
        new_rank = rank01(new_score)
        fold_row = {
            "fold": fold,
            "baseline_models": baseline_names,
            "claude_oof": metrics(y[ix], base_rank),
            "palette_dg": metrics(y[ix], new_rank),
            "rank_blends": {
                str(a): metrics(y[ix], (1 - a) * base_rank + a * new_rank)
                for a in (0.1, 0.25, 0.5, 0.75, 1.0)
            },
        }
        for tag, ft_score in ft_scores.items():
            ft_rank = rank01(ft_score)
            fold_row.setdefault("palette_finetunes", {})[tag] = metrics(y[ix], ft_rank)
            fold_row.setdefault("finetune_rank_blends", {})[tag] = {
                str(a): metrics(y[ix], (1 - a) * base_rank + a * ft_rank)
                for a in (0.1, 0.25, 0.5, 0.75, 1.0)
            }
            pooled_ft[tag].append(ft_rank)
        fold_results.append(fold_row)
        pooled_y.append(y[ix].astype(np.uint8))
        pooled_new.append(new_rank)
        pooled_claude.append(base_rank)
        print(json.dumps(fold_row, ensure_ascii=False), flush=True)

    y_all = np.concatenate(pooled_y)
    new_all = np.concatenate(pooled_new)
    claude_all = np.concatenate(pooled_claude)
    pooled = {
        "validation": "held-out image groups 0/1/2; synthetic pseudo-color views from labeled gray train scenes",
        "target_test_hotspot_rate": TEST_HOTSPOT_RATE,
        "claude_oof": metrics(y_all, claude_all),
        "palette_dg": metrics(y_all, new_all),
        "rank_blends": {
            str(a): metrics(y_all, (1 - a) * claude_all + a * new_all)
            for a in (0.1, 0.25, 0.5, 0.75, 1.0)
        },
        "folds": fold_results,
        "limitation": "This estimates performance on synthetic palette-transformed labeled scenes; actual test pseudo-color images have no labels, so real-test accuracy cannot be measured here.",
    }
    pooled["palette_finetunes"] = {}
    pooled["finetune_rank_blends"] = {}
    for tag, values in pooled_ft.items():
        if len(values) == len(pooled_y):
            ft_all = np.concatenate(values)
            pooled["palette_finetunes"][tag] = metrics(y_all, ft_all)
            pooled["finetune_rank_blends"][tag] = {
                str(a): metrics(y_all, (1 - a) * claude_all + a * ft_all)
                for a in (0.1, 0.25, 0.5, 0.75, 1.0)
            }
    out = RESULTS / "pv_palette_dg_quota_evaluation.json"
    out.write_text(json.dumps(pooled, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"pooled": {"claude_oof": pooled["claude_oof"],
                                  "palette_dg": pooled["palette_dg"],
                                  "rank_blends": pooled["rank_blends"]},
                      "saved": str(out)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
