# -*- coding: utf-8 -*-
"""rebuild_final.ps1 -UseCached 用：重算輸出和參考檔不一致時，印出差異摘要（12/02 fork）。
支援：提交檔 {影像: [物件]}、分數檔 {影像: {面板: 數值 或 {特徵: 數值}}}、命中檔 {影像: [[cx, cy, ...], ...]}；其他檔只比大小與鍵數。
用法：python diff_summary.py <重算檔> <參考檔>
"""
import json, os, sys


def num_list_diff(a, b):
    m = 0.0
    for x, y in zip(a, b):
        if isinstance(x, list) and isinstance(y, list):
            m = max(m, num_list_diff(x, y))
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
            m = max(m, abs(float(x) - float(y)))
    return m


def main(new, ref):
    try:
        A = json.load(open(new, encoding="utf-8")); B = json.load(open(ref, encoding="utf-8"))
    except Exception as e:                                  # 非 JSON（或重算檔損壞）
        print("  [diff] 非 JSON 或無法讀取（%s）：大小 %d vs 參考 %d bytes" % (type(e).__name__, os.path.getsize(new), os.path.getsize(ref)))
        return
    if not isinstance(A, dict) or not isinstance(B, dict):
        print("  [diff] 結構不是 dict：大小 %d vs %d bytes" % (os.path.getsize(new), os.path.getsize(ref))); return
    keys = set(A) | set(B); miss = len(set(B) - set(A)); extra = len(set(A) - set(B))
    sample = next((B[k] for k in B if B[k]), None)
    if isinstance(sample, list) and sample and isinstance(sample[0], dict) and "label" in sample[0]:      # 提交檔
        img = nobj = lab = 0; mcoord = 0.0
        for k in keys:
            a, b = A.get(k, []), B.get(k, [])
            if a == b:
                continue
            img += 1; nobj += abs(len(a) - len(b))
            for x, y in zip(a, b):
                lab += x.get("label") != y.get("label")
                if len(x.get("points", [])) == len(y.get("points", [])):
                    mcoord = max(mcoord, num_list_diff(x["points"], y["points"]))
        print("  [diff] 提交檔：不同的影像 %d 張（缺 %d、多 %d）、物件數差 %d、標籤不同 %d、同物件最大座標差 %.4f px" % (img, miss, extra, nobj, lab, mcoord))
    elif isinstance(sample, dict):                                                                       # 分數檔
        n = diff = 0; m = 0.0
        for k in keys:
            a, b = A.get(k, {}), B.get(k, {})
            for j in set(a) | set(b):
                n += 1
                x, y = a.get(j), b.get(j)
                if x == y:
                    continue
                diff += 1
                if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                    m = max(m, abs(x - y))
                elif isinstance(x, dict) and isinstance(y, dict):
                    m = max(m, max((abs(x[f] - y[f]) for f in set(x) & set(y) if isinstance(x[f], (int, float)) and isinstance(y[f], (int, float))), default=0.0))
        print("  [diff] 分數檔：%d 個面板中 %d 個不同（影像缺 %d、多 %d）、最大絕對差 %.6g" % (n, diff, miss, extra, m))
    elif isinstance(sample, list):                                                                       # 命中檔
        na = sum(len(v) for v in A.values()); nb = sum(len(v) for v in B.values())
        img = sum(1 for k in keys if A.get(k) != B.get(k))
        print("  [diff] 命中檔：命中 %d vs 參考 %d（差 %+d）、不同的影像 %d 張" % (na, nb, na - nb, img))
    else:
        print("  [diff] 其他 dict：鍵 %d vs %d、大小 %d vs %d bytes" % (len(A), len(B), os.path.getsize(new), os.path.getsize(ref)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
