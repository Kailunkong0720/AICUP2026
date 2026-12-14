# -*- coding: utf-8 -*-
"""用官方評分（official_metric.py）在官方分組的驗證折上評估完整流程。

流程和測試集完全相同：infer.py -> reclassify_hotspot.py -> build_submission.assemble()
用法：python eval_official.py fold=0 EO=EO_of0 IR=IR_of0 cls=of0 [hotspot=0.3,0.5,0.8] [skip_infer=1]
                              [mods=IR] [imgsz_IR=1024] [out=preds_xxx.json]
  hotspot：要掃的 hotspot 門檻（逗號分隔），其餘門檻用 thresholds.json
  mods=IR：只推論、只評 IR（比較不同 IR 模型時用；crack 類別不會列入平均）
"""
import json, os, sys
import official_metric as M
from build_submission import assemble

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print(">>", cmd, flush=True)
    if os.system(cmd) != 0:
        sys.exit("failed: " + cmd)


def main(opts):
    k = opts.get("fold", "0")
    py = sys.executable
    mods = opts.get("mods", "EO,IR")
    raw_name = opts.get("out", "preds_of%s.json" % k)
    if opts.get("skip_infer") != "1":
        extra = " ".join("%s=%s" % (a, opts[a]) for a in ("imgsz_IR", "imgsz_EO") if a in opts)
        run('"%s" infer.py val fold=%s EO=%s IR=%s out=%s mods=%s %s'
            % (py, k, opts.get("EO", "EO"), opts.get("IR", "IR"), raw_name, mods, extra))
        run('"%s" reclassify_hotspot.py %s fold=%s' % (py, raw_name, opts.get("cls", "of" + k)))
    raw = json.load(open(os.path.join(HERE, raw_name.replace(".json", "_2stage.json")), encoding="utf-8"))
    ids = json.load(open(os.path.join(HERE, "folds.json")))[k]
    gt = M.load_train_gt(ids, tuple(mods.split(",")))
    refs = M.build_refs(exclude_ids=ids)
    reasons = json.load(open(os.path.join(HERE, "reasons.json"), encoding="utf-8"))
    base = json.load(open(os.path.join(HERE, "thresholds.json")))
    n_gt = {c: sum(o["label"] == c for v in gt.values() for o in v) for c in M.CLASSES}
    cats = sorted({o["cat"] for v in gt.values() for o in v if "cat" in o})
    print("fold %s：%d 張，GT %s，成因類別 %s" % (k, len(ids), n_gt, cats))
    for t in [float(x) for x in opts.get("hotspot", "0.3,0.5,0.8").split(",")]:
        thr = dict(base, hotspot=t)
        pred = assemble(raw, thr, reasons)
        r = M.score(pred, gt, refs)
        n_hot = sum(o["label"] == "hotspot" for v in pred.values() for o in v)
        print("hotspot>=%.2f（送 %d 個） score %.4f | F1_TIoU %.4f %s | F1_TEXT %.4f raw %.4f %s"
              % (t, n_hot, r["score"], r["F1_TIoU"],
                 {c: round(v, 4) for c, v in r["per_class"].items()},
                 r["F1_TEXT"], r["raw"], {c: round(v, 3) for c, v in r["per_cause"].items()}), flush=True)


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
