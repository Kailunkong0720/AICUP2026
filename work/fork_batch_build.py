# -*- coding: utf-8 -*-
"""fork（12/02）：重建主線 12/02 分組測試的批次檔（原本是終端機臨時程式），供 fork2_caladd.py / fork2_llp_cal.py 當標籤輸入。
定義（主線看板 12/02 05:00 / 05:50）：
  gtadd：批次 = 「前檔 → 後檔」新增的彩色 hotspot 中，base 沒選者依 score 由高到低取前 k → 改標 hotspot（理由句 = base 最常見那句）
         例：GT120A15 = LLPRM15 + SUPADD120 批（SUPADD90 → SUPADD120）中 mix 較高的 15 片
  gtrm ：批次中仍在 base 選片者依 score 由低到高取前 k → 改回 solar_panel（拿掉理由）
         例：GTS90RM10 = GTPU80RM10 − SUPADD90 批（SUPADD60 → SUPADD90）PU 最低 10 片；GTCXRM10 = GTPU80RM10 − CX 加片（A80 → CX80）LLP 最低 10 片
  score：mix（preds_test_selTC_consq_best 的主版本 mix）| pu（pu_marker_scores.json）| llp（sup_llp_scores.json）
用法：python fork_batch_build.py mode=gtadd|gtrm base=<提交檔> a=<批次前檔> b=<批次後檔> score=mix|pu|llp k=<片數> out=<輸出> [nosq=1（排除方框面板）]
"""
import collections, hashlib, json, os, sys
import color_base
import sq_cnn_add as A
from fs_eval import color_hot

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def main(o):
    d, keys, sel, by = color_base.load()
    L = lambda f: json.load(open(os.path.join(ROOT, f), encoding="utf-8"))
    ch = lambda f: color_hot(L(f), d, sel, by)[0]
    batch = ch(o["b"]) - ch(o["a"])
    if o["score"] == "mix":
        sc = lambda x: sel[x[0]][x[1]]["mix"]
    else:
        J = json.load(open(os.path.join(HERE, {"pu": "pu_marker_scores.json", "llp": "sup_llp_scores.json"}[o["score"]])))
        sc = lambda x: J[x[0]][str(x[1])]
    S = L(o["base"]); cur, kj = color_hot(S, d, sel, by)
    M = set(A.panels(json.load(open(os.path.join(HERE, "sq_cnn_hits_r2_f.json"))), sel, by)) if o.get("nosq") == "1" else set()
    k = int(o["k"])
    if o["mode"] == "gtadd":
        R = sorted([x for x in batch if x not in cur and x in kj and x not in M], key=lambda x: -sc(x))[:k]
        reason = collections.Counter(S[kk][i].get("reason") for x in cur for kk, i in [kj[x]]).most_common(1)[0][0]
        for x in R:
            kk, i = kj[x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
    else:
        R = sorted([x for x in batch if x in cur and x not in M], key=lambda x: sc(x))[:k]
        for x in R:
            kk, i = kj[x]; S[kk][i] = {"label": "solar_panel", "points": S[kk][i]["points"]}
    out = os.path.join(ROOT, o["out"]); assert not os.path.exists(out), "檔名已存在"
    json.dump(S, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("%s 批次 %d 片 → %d 片 → %s（SHA-256 %s）" % (o["mode"], len(batch), len(R), o["out"], hashlib.sha256(open(out, "rb").read()).hexdigest().upper()))


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
