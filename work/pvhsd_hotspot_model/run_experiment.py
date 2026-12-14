# -*- coding: utf-8 -*-
"""Group-held-out PV-HSD local-hotspot detector pretraining.

This is a model-learning experiment, not a submission builder. PV-HSD supplies
local hotspot boxes; AICUP supplies panel-level labels. Keep every PV-HSD
acquisition prefix in one split to avoid near-frame leakage.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
import zipfile

ROOT = pathlib.Path((lambda q: (__import__("sys").path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))), __import__("ext_path").dev(q))[1])(r"D:\AICUP_ext\PV-HSD-2025"))
ARCHIVE = ROOT / "PV-HSD-2025.zip"
DATA = ROOT / "data"
WEIGHTS = pathlib.Path(__file__).resolve().parent.parent / "yolo11m-seg.pt"
PROJECT = ROOT / "runs"
RUN_NAME = "pvhsd_local_hotspot_yolo11m_1024_group20_aug1"
SEED = 27112026


def prepare() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    marker = DATA / ".extracted_from_pvhsd_2025"
    if not marker.exists():
        root = DATA.resolve()
        with zipfile.ZipFile(ARCHIVE) as zf:
            for name in zf.namelist():
                target = (DATA / name).resolve()
                if root not in target.parents and target != root:
                    raise ValueError(f"archive path escapes destination: {name}")
            zf.extractall(DATA)
        marker.write_text("source=PV-HSD-2025.zip\n", encoding="utf-8")

    images: list[pathlib.Path] = []
    for split in ("train", "valid"):
        found = list((DATA / split / "images").glob("*.JPG"))
        if not found:
            found = list((DATA / split / "images").glob("*.jpg"))
        images.extend(found)
    images.sort()
    groups: dict[str, list[pathlib.Path]] = {}
    boxes = 0
    empty = 0
    for image in images:
        group = image.stem.split("_", 1)[0]
        label = image.parents[1] / "labels" / f"{image.stem}.txt"
        if not label.exists():
            raise FileNotFoundError(label)
        lines = [line.split() for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            empty += 1
        for row in lines:
            if len(row) != 5 or row[0] != "0":
                raise ValueError(f"unexpected annotation in {label}: {row}")
            vals = [float(x) for x in row[1:]]
            if any(not 0.0 <= x <= 1.0 for x in vals) or vals[2] <= 0 or vals[3] <= 0:
                raise ValueError(f"invalid normalized box in {label}: {row}")
        boxes += len(lines)
        groups.setdefault(group, []).append(image)

    # A deterministic 20% group holdout; prefix is the source acquisition ID.
    train_images: list[pathlib.Path] = []
    val_images: list[pathlib.Path] = []
    val_groups: list[str] = []
    for group, members in sorted(groups.items()):
        bucket = int.from_bytes(hashlib.sha256(f"{SEED}:{group}".encode()).digest()[:4], "big") % 5
        if bucket == 0:
            val_groups.append(group)
            val_images.extend(members)
        else:
            train_images.extend(members)
    if not val_images or not train_images:
        raise RuntimeError("empty train/validation split")

    def write_list(name: str, rows: list[pathlib.Path]) -> None:
        (DATA / name).write_text("\n".join(p.as_posix() for p in rows) + "\n", encoding="utf-8")

    write_list("group_train.txt", train_images)
    write_list("group_val.txt", val_images)
    yaml = (
        f"path: {DATA.as_posix()}\n"
        "train: group_train.txt\n"
        "val: group_val.txt\n"
        "names:\n  0: hotspot\n"
    )
    (DATA / "group_data.yaml").write_text(yaml, encoding="utf-8")
    summary = {
        "archive": str(ARCHIVE), "images": len(images), "boxes": boxes,
        "source_splits_included": ["train", "valid"], "official_test_included": False,
        "empty_label_images": empty, "groups": len(groups),
        "train_images": len(train_images), "val_images": len(val_images),
        "train_groups": len(groups) - len(val_groups), "val_groups": len(val_groups),
        "val_group_ids": val_groups, "seed": SEED,
        "split_rule": "sha256(seed:filename_prefix_before_first_underscore) mod 5 == 0",
        "augmentations": {
            "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.18,
            "fliplr": 0.5, "flipud": 0.5, "scale": 0.25,
            "translate": 0.05, "mosaic": 0.0, "mixup": 0.0,
        },
    }
    (ROOT / "group_split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "val_group_ids"}, ensure_ascii=False), flush=True)


def train() -> None:
    from ultralytics import YOLO

    if not (DATA / "group_data.yaml").exists():
        prepare()
    if not WEIGHTS.exists():
        raise FileNotFoundError(WEIGHTS)
    # Initialize a detection model from the locally cached COCO segmentation
    # backbone; only local hotspot boxes are the detection targets.
    model = YOLO("yolo11m.yaml").load(str(WEIGHTS))
    model.train(
        data=str(DATA / "group_data.yaml"), epochs=100, patience=18,
        imgsz=1024, batch=8, device=0, workers=4, seed=SEED,
        deterministic=True, project=str(PROJECT), name=RUN_NAME,
        exist_ok=True, verbose=False, close_mosaic=0,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.18,
        fliplr=0.5, flipud=0.5, degrees=0.0, translate=0.05,
        scale=0.25, mosaic=0.0, mixup=0.0, copy_paste=0.0,
        plots=True,
    )


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "prepare"
    if mode == "prepare":
        prepare()
    elif mode == "train":
        train()
    else:
        raise SystemExit("usage: run_experiment.py [prepare|train]")
