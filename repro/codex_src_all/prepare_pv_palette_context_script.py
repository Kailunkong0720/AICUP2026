from pathlib import Path
src=Path(__import__("os").path.join(__import__("codex_paths").CODEX, "src", "train_pv_palette_dg.py")).read_text(encoding='utf-8')

def once(old,new):
    global src
    count=src.count(old)
    if count < 1:
        raise RuntimeError(f'expected one replacement, found {count}: {old[:80]!r}')
    src=src.replace(old,new,1)

once('CACHE = OUT / "cache" / "pv_color_panel_views_v1.npz"','CACHE = OUT / "cache" / "pv_color_panel_context_m30_v1.npz"')
once('MODELS = OUT / "models" / "pv_palette_dg"','MODELS = OUT / "models" / "pv_palette_context_dg"')
# Only the pseudo-color cache-building block uses margin-expanded crops.
a,b=src.split('def load_color_views',1)
block,c=b.split('\ndef average_precision',1)
if block.count('H.set_margin(0)') != 1: raise RuntimeError('unexpected margin setting in color-view builder')
block=block.replace('H.set_margin(0)','H.set_margin(0.3)',1)
src=a+'def load_color_views'+block+'\ndef average_precision'+c
once('def run_cv():\n    Xg, y, ids = H.load_dataset()','def run_cv():\n    H.set_crop(64, 96)\n    H.set_margin(0.3)\n    Xg, y, ids = H.load_dataset()')
once('def run_final():\n    """Train full-data seeds after CV; checkpoints stay under D:."""\n    Xg, y, ids = H.load_dataset()','def run_final():\n    """Train full-data seeds after CV; checkpoints stay under D:."""\n    H.set_crop(64, 96)\n    H.set_margin(0.3)\n    Xg, y, ids = H.load_dataset()')
once('stem = f"pv_palette_dg_f{fold}_s{seed}"','stem = f"pv_palette_context_dg_f{fold}_s{seed}"')
once('stem=f"pv_palette_dg_all_s{seed}"','stem=f"pv_palette_context_dg_all_s{seed}"')
once('RESULTS / "pv_palette_dg_cv.json"','RESULTS / "pv_palette_context_dg_cv.json"')
once('for tag in ("sw_lr1aug", "sw_lr1augc", "sw_lr1augz", "sw_lr1augs"):','for tag in ("sw_lr1aug", "sw_cslr1", "sw_lr1augc", "sw_lr1augz", "sw_lr1augs"):')
once('    result = {\n        "fold": fold, "seed": seed,','    baseline_all_scores = []\n    result = {\n        "fold": fold, "seed": seed,')
once('            preds.append(model_predict(baseline, Xc[val_idx]))\n            names.append(name)','            baseline_scores = model_predict(baseline, Xc[val_idx])\n            preds.append(baseline_scores)\n            baseline_all_scores.append(baseline_scores)\n            names.append(name)')
old='    with open(RESULTS / f"{stem}.json", "w", encoding="utf-8") as f:\n        json.dump(result, f, ensure_ascii=False, indent=2)'
new='    baseline_rank = np.mean([pct_rank(p) for p in baseline_all_scores], axis=0)\n    result["claude_baseline_combined"] = score_metrics(y[val_idx], baseline_rank, ids[val_idx])\n    np.savez_compressed(RESULTS / f"{stem}_oof_scores.npz", y=y[val_idx].astype(np.uint8), ids=ids[val_idx].astype("U16"), context_score=pred_color.astype(np.float32), claude_score=baseline_rank.astype(np.float32))\n    with open(RESULTS / f"{stem}.json", "w", encoding="utf-8") as f:\n        json.dump(result, f, ensure_ascii=False, indent=2)'
once(old,new)
once('"method": "paired gray/pseudo-color supervised views + cross-view prediction consistency + contrast, gamma, blur, crop/scale and noise perturbations",','"method": "paired gray/pseudo-color supervised views + cross-view prediction consistency + contrast, gamma, blur, crop/scale and noise perturbations, with 30% panel-context margin",')
once('"arch": ARCH, "epochs": EPOCHS, "lr": LR, "batch_per_view": BASE_BATCH,','"arch": ARCH, "epochs": EPOCHS, "lr": LR, "batch_per_view": BASE_BATCH, "panel_margin": 0.3,')
out=Path(__import__("os").path.join(__import__("codex_paths").CODEX, "src", "train_pv_palette_context_dg.py"))
out.write_text(src,encoding='utf-8')
print(f'created {out} ({len(src)} chars)')

