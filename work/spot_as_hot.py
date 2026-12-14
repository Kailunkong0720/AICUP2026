# -*- coding: utf-8 -*-
"""彩色 IR 面板改用「局部熱斑分數」決定 hotspot（灰階面板維持原分類器）。

官方 fold 0（G02，遠拍密集、每張約 80 片面板）上：熱斑分數 AUC 0.999、hotspot TIoU 0.685，
遠勝分類器（0.438）；但在近拍場景（G04）很差。彩色測試圖平均每張 82 片面板，屬於遠拍密集，
所以只對彩色面板改用熱斑分數。門檻用 G02 校準（G02 最佳時送 250 個 -> 熱斑分數 11.61）。

做法：彩色面板的 hot 改成 1.0（spot >= 門檻）或 0.0，原分類器分數另存在 hot_cls。
輸出可直接給 hybrid_ir.py / build_submission.py（hotspot_color 設 0.5 即可）。
用法：python spot_as_hot.py <有 spot 欄位的 _2stage 檔> <輸出檔> [spot=11.61]
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main(src, out, thr):
    d = json.load(open(os.path.join(HERE, src), encoding="utf-8"))
    n = 0
    for v in d.values():
        for o in v:
            if o.get("color"):
                o["hot_cls"] = o["hot"]
                o["hot"] = 1.0 if o.get("spot", 0) >= thr else 0.0
                n += o["hot"] == 1.0
    json.dump(d, open(os.path.join(HERE, out), "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote %s：彩色 hotspot %d 片（spot >= %.2f）" % (out, n, thr))


if __name__ == "__main__":
    opts = dict(a.split("=", 1) for a in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], float(opts.get("spot", 11.61)))
