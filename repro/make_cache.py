# -*- coding: utf-8 -*-
r"""建立 rebuild_final.ps1 -UseCached 的參考中間輸出快取（12/02 fork）。
從 rebuild_final.ps1 解析每個檢查點（Check 目標 + 預期 SHA）以及產生它的指令，挑出「神經網路 / 學習模型 / 版本相關影像處理」步驟的輸出，
連同第 41 步的外部分數輸入，從專案現有檔複製到 <快取資料夾>\<相對路徑把 \ / : 換成 __>，並寫 SHA256SUMS.txt 與 cache_index.csv。
只複製「現有檔 SHA = 腳本預期 SHA」的檔；最終送審檔與其他確定性 CPU 步驟的輸出不放（它們必須由快取的中間輸出重算得到）。
用法：python repro\make_cache.py [out=final_package_1202\cache]
"""
import csv, hashlib, os, re, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
# 產生「需要快取的輸出」的指令（腳本名）
PRODUCERS = {
    "orient_add.py": "GPU 分類器（orient_rescore）", "quad_apply.py": "GPU 四角點細修", "dense_regrid.py": "GPU 細修（補格）",
    "color_refine.py": "GPU 彩色外框細修", "close_repair.py": "GPU 結構修補", "auto_chain.py": "GPU OBB / 分割流程",
    "conan_pvhsd_test_score.py": "GPU 外部偵測器", "conan_hsa_score.py": "GPU 外部模型", "sq_cnn.py": "GPU 方框 CNN",
    "sq_cnn_add.py": "方框 CNN 後處理（隨 CNN）", "sq_marker.py": "OpenCV 影像處理（版本相關）", "sq_filter1.py": "OpenCV 影像處理（版本相關）",
    "sq_filter2.py": "OpenCV 影像處理（版本相關）", "pu_marker.py": "HistGB（CPU 學習模型）", "sup_color.py": "HistGB（CPU 學習模型）",
    "sup_llp.py": "HistGB（CPU 學習模型）", "fork2_caladd.py": "MLP（CPU 學習模型，20 執行緒）", "cell_grid_feats.py": "OpenCV 影像處理（版本相關）",
}
# 第 41 步的外部分數輸入（其他分身的 GPU 模型產生，鏈內不重建）
EXT_INPUTS = {"dt_feats.json", "conan_pvpanel_all_scores.json", "conan_pvpanel_v2_scores.json", "fork2_musc_top5_scores.json",
              "fork2_pvhsd_l11_max_scores.json", "main_pvhsd_p2_max_scores.json",
              "dllp_cnn_val.npy", "dllp_cnn_scores.json",            # 12/04 第 58 步：DLLP-CNN 分數（GPU 訓練不逐位元）
              "dllp_cnn2_scores.json", "dllp_cnn3_scores.json"}      # 12/04 第 60 步：DLLP-CNN 第 2 / 3 版分數（同上）
NEVER = re.compile(r"CALADD20\.json$")          # 最終送審檔永遠不放快取


def key_of(rel):
    return re.sub(r"[\\/:]", "__", rel)


def parse():
    L = open(os.path.join(HERE, "rebuild_final.ps1"), encoding="utf-8-sig").read().splitlines()
    var = {"$C": "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL", "$V": "submission_AUTO_OBBT_EOP_FF26LIS_A80"}
    var["$R"] = var["$C"] + "_SQ45_T8_CN65_R2"; var["$S"] = var["$R"] + "_PU80_RM80"
    out, last, step = [], None, "?"
    for l in L:
        m = re.match(r"# (?:=+ 12/02 )?[Ss]tep (\S+)", l)
        if m:
            step = m.group(1).rstrip(":")
        m = re.match(r"\s*& \$py (\S+)", l)
        if m:
            last = m.group(1)
        m = re.match(r'\s*Check \(Join-Path \$(root|ro) "([^"]+)"\) "([0-9A-F]{64})"', l)
        if m:
            base, rel, sha = m.groups()
            for v, s in sorted(var.items(), key=lambda kv: -len(kv[0])):
                rel = rel.replace("${%s}" % v[1:], s).replace(v, s)
            rel = rel if base == "root" else os.path.join("repro_out", rel)
            out.append((step, last, rel.replace("/", "\\"), sha))
    return out


def main(outdir):
    dst = os.path.join(ROOT, outdir); os.makedirs(dst, exist_ok=True)
    rows, seen = [], set()
    for step, prod, rel, sha in parse():
        leaf = os.path.basename(rel)
        if NEVER.search(leaf) or rel in seen:
            continue
        why = PRODUCERS.get(prod) if not rel.startswith("repro_out") else None
        if prod == "sq_cnn_add.py" and not leaf.endswith("_f.json"):
            why = None                                       # sq_cnn_add 的提交檔輸出是確定性的，不放
        if leaf in EXT_INPUTS:
            why = "外部分數輸入（鏈內不重建）"
        if not why:
            continue
        src = os.path.join(ROOT, rel)
        got = hashlib.sha256(open(src, "rb").read()).hexdigest().upper() if os.path.exists(src) else "（缺檔）"
        if got != sha:
            print("跳過（現有檔 SHA 和腳本預期不同）：%s %s" % (rel, got[:16])); continue
        shutil.copyfile(src, os.path.join(dst, key_of(rel))); seen.add(rel)
        rows.append((key_of(rel), rel, sha, step, prod, why, os.path.getsize(src)))
    # 12/04：repro\cache_extra.txt 列的根目錄檔（重現鏈不產生的排行榜實驗檔 = 第 60 步的批次標籤輸入），以檔名為鍵
    ex = os.path.join(HERE, "cache_extra.txt")
    for rel in ([l.strip() for l in open(ex, encoding="utf-8") if l.strip() and not l.startswith("#")] if os.path.exists(ex) else []):
        src = os.path.join(ROOT, rel)
        if rel in seen or not os.path.exists(src):
            continue
        h = hashlib.sha256(open(src, "rb").read()).hexdigest().upper()
        shutil.copyfile(src, os.path.join(dst, key_of(rel))); seen.add(rel)
        rows.append((key_of(rel), rel, h, "60", "cnn_ens_build.py 批次輸入", "鏈外排行榜實驗檔（cache_extra.txt）", os.path.getsize(src)))
    with open(os.path.join(dst, "SHA256SUMS.txt"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write("%s  %s\n" % (r[2].lower(), r[0]))
    with open(os.path.join(dst, "cache_index.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["cache_file", "relative_path", "sha256", "step", "producer", "why", "bytes"]); w.writerows(rows)
    print("快取 %d 個檔、%.1f MB → %s" % (len(rows), sum(r[6] for r in rows) / 1e6, dst))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o.get("out", os.path.join("final_package_1202", "cache")))
