# -*- coding: utf-8 -*-
"""訓練 EO / IR 兩個 YOLO 分割模型。

用法：python train.py EO|IR [epochs] [fold=K | data=<yaml名>] [aug=base|strong] [model=yolo11m-seg.pt]
                      [imgsz=N] [batch=N] [name=<run名>]
      python train.py EO|IR resume [name=...]   （從 last.pt 接續中斷的訓練）

fold=K 時使用 datasets_all/<mod>/foldK.yaml（依場景切分的 GroupKFold），
輸出到 runs/<mod>_f<K>_<aug>；不給 fold 時用舊的隨機切分 datasets/<mod>。
"""
import os, sys
import torch
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = {
    # EO 是 1920x1080，面板很小，用較大的輸入尺寸；
    # 單張物件數很多，batch 大於 2 會超過 16GB 顯示記憶體而變很慢
    "EO": dict(imgsz=1280, batch=2),
    "IR": dict(imgsz=640, batch=16),
}
AUG = {
    "base": dict(degrees=0, flipud=0.0, fliplr=0.5),
    # 測試集是全新場景、面板方向多變：加任意角度旋轉、上下翻轉、亮度與尺度變化、
    # 以及 copy-paste（把瑕疵貼到其他面板上，增加少量異常類別的樣本）
    "strong": dict(degrees=180, flipud=0.5, fliplr=0.5, hsv_v=0.5, scale=0.6,
                   copy_paste=0.3, mixup=0.1),
}
# EO 單張物件數多，copy_paste / mixup 會讓物件數暴增而顯示記憶體不足，EO 版拿掉這兩項
AUG_EO_OVERRIDE = {"strong": dict(copy_paste=0.0, mixup=0.0)}

if __name__ == "__main__":
    # 限制 PyTorch 只用 90% 顯示記憶體：快取超過上限時會先釋放，
    # 避免 Windows 把溢出的部分放到系統記憶體而讓訓練慢 5 倍以上
    torch.cuda.set_per_process_memory_fraction(0.9)
    mod = sys.argv[1]
    opts = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    pos = [a for a in sys.argv[2:] if "=" not in a]
    if pos and pos[0] == "resume":
        name = opts.get("name", mod)
        YOLO(os.path.join(HERE, "runs", name, "weights", "last.pt")).train(resume=True)
        sys.exit()
    epochs = int(pos[0]) if pos else 100
    aug = opts.get("aug", "base")
    if "data" in opts:
        # 例如 data=fold0_c（含假彩色 IR）或 data=all_c（全部資料，最終模型）
        data = os.path.join(HERE, "datasets_all", mod, "%s.yaml" % opts["data"])
        name = "%s_%s_%s" % (mod, opts["data"], aug)
    elif "fold" in opts:
        data = os.path.join(HERE, "datasets_all", mod, "fold%s.yaml" % opts["fold"])
        name = "%s_f%s_%s" % (mod, opts["fold"], aug)
    else:
        data = os.path.join(HERE, "datasets", mod, "data.yaml")
        name = mod
    name = opts.get("name", name)
    cfg = dict(CFG[mod])
    # imgsz= / batch= 覆寫預設（例如 IR 用 1024 讓遠拍密集場景的小面板更好偵測）
    for k in ("imgsz", "batch"):
        if k in opts:
            cfg[k] = int(opts[k])
    # 其他訓練參數直接覆寫，例如 mask_ratio=2（遮罩用較高解析度算 loss）、close_mosaic=20、lr0=0.001
    cfg["close_mosaic"] = 10
    for k, typ in (("mask_ratio", int), ("close_mosaic", int), ("mosaic", float), ("lr0", float),
                   ("lrf", float), ("weight_decay", float), ("optimizer", str), ("cos_lr", lambda v: v == "1"),
                   ("warmup_epochs", float), ("patience", int)):
        if k in opts:
            cfg[k] = typ(opts[k])
    cfg.setdefault("patience", 30)
    model = YOLO(opts.get("model", "yolo11m-seg.pt"))
    model.train(
        data=data, epochs=epochs, workers=4, seed=0,
        project=os.path.join(HERE, "runs"), name=name, exist_ok=True, **cfg,
        **dict(AUG[aug], **(AUG_EO_OVERRIDE.get(aug, {}) if mod == "EO" else {})),
    )
