"""Create a blinded, fold-balanced IR panel review pack; never alter labels."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import rankdata


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
TRAIN_IR = SOURCE / "9_16_train_set" / "train" / "IR"
RESULTS = ROOT / "results"
CACHE = ROOT / "cache"
OUT_DIR = RESULTS / "pv_blind_label_review"
OOF_META = RESULTS / "pv_size_conditional_rank_oof_features.npz"
INCUMBENT = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
PAIR_FILES = [
    RESULTS / "pv_nested_group_pairwise_full_oof_scores.npz",
    RESULTS / "pv_nested_group_pairwise_full_oof_seed48_scores.npz",
    RESULTS / "pv_nested_group_pairwise_full_oof_seed49_scores.npz",
    RESULTS / "pv_nested_group_pairwise_ckptbce_seed51_scores.npz",
]
VIEWS = CACHE / "pv_color_panel_views_v1.npz"
KEY_OUT = CACHE / "pv_blind_label_review_answer_key.json"

ALPHA = 0.257
HARD_CASES_PER_CLASS = 6
CONTROLS_PER_CLASS = 2
SEED = 20261026
PAGE_ROWS = 4
PAGE_COLS = 4
TILE_W = 480
TILE_H = 224

sys.path.insert(0, str(WORK))
import hotspot_cls as H  # noqa: E402


def rank01(values: np.ndarray) -> np.ndarray:
    if len(values) < 2:
        return np.full(len(values), 0.5)
    return (rankdata(values, method="average") - 1) / (len(values) - 1)


def scene_and_panel(case: dict, X: np.ndarray) -> tuple[Image.Image, Image.Image, Image.Image]:
    image_id = case["image_id"]
    label_path = TRAIN_IR / "label" / f"{image_id}.json"
    image_path = TRAIN_IR / "image" / f"{image_id}.jpg"
    labels = json.loads(label_path.read_text(encoding="utf-8"))
    shapes = [s for s in labels["shapes"] if len(s.get("points", [])) >= 3]
    polygon = np.asarray(shapes[case["panel_index"]]["points"], dtype=np.float32)
    gray = H.read_gray(str(image_path))
    h, w = gray.shape

    x0, y0 = polygon.min(axis=0)
    x1, y1 = polygon.max(axis=0)
    pad = 0.65 * max(x1 - x0, y1 - y0)
    left = max(0, int(np.floor(x0 - pad)))
    top = max(0, int(np.floor(y0 - pad)))
    right = min(w, int(np.ceil(x1 + pad)))
    bottom = min(h, int(np.ceil(y1 + pad)))
    context = gray[top:bottom, left:right]
    if context.size == 0:
        context = gray
        left = top = 0
    context_image = Image.fromarray(context).convert("RGB")
    scale_x = context_image.width / max(right - left, 1)
    scale_y = context_image.height / max(bottom - top, 1)
    draw = ImageDraw.Draw(context_image)
    points = [((float(px) - left) * scale_x, (float(py) - top) * scale_y)
              for px, py in polygon]
    draw.line(points + [points[0]], fill=(255, 255, 255), width=3)
    fit = min(150 / max(context_image.width, 1), 164 / max(context_image.height, 1))
    context_image = context_image.resize(
        (max(1, round(context_image.width * fit)), max(1, round(context_image.height * fit))),
        Image.Resampling.LANCZOS,
    )
    context_canvas = Image.new("RGB", (150, 164), "black")
    context_canvas.paste(context_image, ((150-context_image.width)//2,
                                         (164-context_image.height)//2))

    gray_crop = np.clip(X[2] * 255, 0, 255).astype(np.uint8)
    gray_image = Image.fromarray(gray_crop, mode="L").convert("RGB")
    gray_image = gray_image.resize((96, 144), Image.Resampling.BILINEAR)

    local = np.clip((X[1] + 1) * 127.5, 0, 255).astype(np.uint8)
    import cv2
    local_rgb = cv2.cvtColor(cv2.applyColorMap(local, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    local_image = Image.fromarray(local_rgb).resize((96, 144), Image.Resampling.BILINEAR)
    return context_canvas, gray_image, local_image


def distinct_image_rows(candidates: np.ndarray, ids: np.ndarray, used: set[str],
                        count: int, reverse: bool) -> list[int]:
    chosen = []
    for index in candidates:
        image_id = str(ids[index])
        if image_id in used:
            continue
        chosen.append(int(index))
        used.add(image_id)
        if len(chosen) >= count:
            break
    return chosen


def render_page(cases: list[dict], page: int, X_by_oof: dict[int, np.ndarray]) -> Path:
    image = Image.new("RGB", (PAGE_COLS*TILE_W, PAGE_ROWS*TILE_H), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 20)
        small = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 15)
    except OSError:
        font, small = ImageFont.load_default(), ImageFont.load_default()

    for pos, case in enumerate(cases):
        col, row = pos % PAGE_COLS, pos // PAGE_COLS
        x0, y0 = col*TILE_W, row*TILE_H
        draw.text((x0+12, y0+5), case["case_id"], fill="black", font=font)
        panel_views = scene_and_panel(case, X_by_oof[case["oof_index"]])
        items = [("Scene", panel_views[0], 150),
                 ("Panel IR", panel_views[1], 96),
                 ("Relative heat", panel_views[2], 96)]
        x = x0 + 12
        for label, panel_image, width in items:
            draw.text((x, y0+35), label, fill="black", font=small)
            image.paste(panel_image, (x, y0+54))
            x += width + 12
        draw.rectangle((x0+2, y0+2, x0+TILE_W-3, y0+TILE_H-3), outline=(180, 180, 180), width=1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"blind_review_{page:02d}.png"
    image.save(path, optimize=True)
    return path


def main() -> None:
    metadata = np.load(OOF_META, allow_pickle=False)
    incumbent = np.load(INCUMBENT, allow_pickle=False)
    views = np.load(VIEWS, allow_pickle=False)
    oof_ids = metadata["ids"].astype(str)
    folds = metadata["fold_ids"].astype(np.uint8)
    y = metadata["y"].astype(np.uint8)
    X_cache = views["X_color"]
    cache_ids = views["ids"].astype(str)
    if not np.array_equal(incumbent["y"].astype(np.uint8), y):
        raise RuntimeError("OOF labels are not aligned")

    fold_map = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    X_by_oof: dict[int, np.ndarray] = {}
    panel_indices: dict[int, int] = {}
    for fold in (0, 1, 2):
        image_ids = fold_map[str(fold)]
        cache_mask = np.isin(cache_ids, image_ids)
        oof_mask = folds == fold
        cache_idx = np.flatnonzero(cache_mask)
        oof_idx = np.flatnonzero(oof_mask)
        if not np.array_equal(cache_ids[cache_idx], oof_ids[oof_idx]):
            raise RuntimeError(f"fold {fold}: feature-cache rows do not align with OOF rows")
        if not np.array_equal(views["y"][cache_idx].astype(np.uint8), y[oof_idx]):
            raise RuntimeError(f"fold {fold}: feature-cache labels do not align with OOF rows")
        counters: dict[str, int] = {}
        for cache_i, oof_i in zip(cache_idx, oof_idx):
            image_id = str(cache_ids[cache_i])
            panel_indices[int(oof_i)] = counters.get(image_id, 0)
            counters[image_id] = panel_indices[int(oof_i)] + 1
            X_by_oof[int(oof_i)] = X_cache[cache_i]

    seed_scores = []
    for file in PAIR_FILES:
        data = np.load(file, allow_pickle=False)
        if not np.array_equal(data["y"].astype(np.uint8), y):
            raise RuntimeError(f"labels are misaligned in {file.name}")
        if not np.array_equal(data["fold_ids"].astype(np.uint8), folds):
            raise RuntimeError(f"folds are misaligned in {file.name}")
        seed_scores.append(data["erm_color_oof"].astype(np.float64))

    seed_ranks = np.empty((len(seed_scores), len(y)), dtype=np.float64)
    for fold in (0, 1, 2):
        mask = folds == fold
        for seed_i, values in enumerate(seed_scores):
            seed_ranks[seed_i, mask] = rank01(values[mask])
    mean_rank = seed_ranks.mean(axis=0)
    combined = 0.743 * incumbent["incumbent_rank"].astype(np.float64) + 0.257 * mean_rank

    rng = np.random.default_rng(SEED)
    chosen = []
    used_images: set[str] = set()
    for fold in (0, 1, 2):
        fold_idx = np.flatnonzero(folds == fold)
        fold_pos = fold_idx[y[fold_idx] == 1]
        fold_neg = fold_idx[y[fold_idx] == 0]
        high_neg = fold_neg[np.argsort(-combined[fold_neg], kind="stable")]
        low_pos = fold_pos[np.argsort(combined[fold_pos], kind="stable")]
        fp_rows = distinct_image_rows(high_neg, oof_ids, used_images, HARD_CASES_PER_CLASS, True)
        fn_rows = distinct_image_rows(low_pos, oof_ids, used_images, HARD_CASES_PER_CLASS, False)
        if len(fp_rows) != HARD_CASES_PER_CLASS or len(fn_rows) != HARD_CASES_PER_CLASS:
            raise RuntimeError(f"fold {fold}: could not select enough unique hard cases")
        chosen.extend((idx, "hard") for idx in fp_rows + fn_rows)

        for class_label, rows in ((0, fold_neg), (1, fold_pos)):
            unused = np.asarray([idx for idx in rows if str(oof_ids[idx]) not in used_images], dtype=np.int64)
            rng.shuffle(unused)
            control_rows = distinct_image_rows(unused, oof_ids, used_images,
                                               CONTROLS_PER_CLASS, False)
            if len(control_rows) != CONTROLS_PER_CLASS:
                raise RuntimeError(f"fold {fold}: could not select enough unique controls")
            chosen.extend((idx, "control") for idx in control_rows)

    rng.shuffle(chosen)
    cases = []
    answer_key = []
    for number, (idx, selection_type) in enumerate(chosen, start=1):
        image_id = str(oof_ids[idx])
        case_id = f"Case {number:02d}"
        case = {"case_id": case_id, "oof_index": int(idx), "image_id": image_id,
                "panel_index": int(panel_indices[idx])}
        cases.append(case)
        answer_key.append({
            "case_id": case_id,
            "image_id": image_id,
            "panel_index": int(panel_indices[idx]),
            "oof_index": int(idx),
            "held_out_fold": int(folds[idx]),
            "selection": selection_type,
            "true_label": int(y[idx]),
            "oof_blended_rank": float(combined[idx]),
        })

    page_paths = []
    cases_per_page = PAGE_ROWS * PAGE_COLS
    for start in range(0, len(cases), cases_per_page):
        page_paths.append(str(render_page(cases[start:start+cases_per_page],
                                          start//cases_per_page+1, X_by_oof)))
    KEY_OUT.write_text(json.dumps(answer_key, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
    instructions = (
        "# Blind IR panel review\n\n"
        "Each case shows the local IR scene, the panel crop, and relative heat contrast. "
        "The case order is randomized; original labels, model scores, and selection reasons are hidden.\n\n"
        "For each panel, independently mark: **hotspot present**, **no hotspot**, or **uncertain**. "
        "Use the competition criterion: a hotspot is a clearly warmer localized region within the panel. "
        "Record confidence (high / medium / low). Do not infer the answer from neighboring cases. "
        "Do not change training labels based on this screen alone; uncertain cases stay unchanged.\n\n"
        "The answer key is kept separately under the local cache folder so the review pages remain blind.\n"
    )
    readme = OUT_DIR / "README.md"
    readme.write_text(instructions, encoding="utf-8")
    print(json.dumps({"cases": len(cases), "pages": page_paths,
                      "instructions": str(readme), "answer_key_saved_separately": True},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
