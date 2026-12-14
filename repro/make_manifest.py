# -*- coding: utf-8 -*-
r"""重產 final_package_1202\MANIFEST.md（12/04 fork）：最終送審檔、第 34 步以後腳本實際呼叫的程式、輔助模組、權重 / 關鍵中間檔、
repro 副本、快取說明，全部重算 SHA-256。
用法：python repro\make_manifest.py final=<最終送審檔名（專案根目錄）> score=<Public 分數> step=<步驟號>
"""
import hashlib, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); W = os.path.join(ROOT, "work")
PKG = os.path.join(ROOT, "final_package_1202")
HELPERS = ["color_base.py", "fs_eval.py", "syn_eval.py", "screen.py", "select_color.py", "mix_scores.py", "pdg_blend.py", "pdg3_build.py",
           "fork2_llp_cal.py", "hotspot_cls.py", "ir_color.py", "quad_refine.py", "dt_feats.py", "dllp.py", "dllp_cnn.py", "dllp_cnn2.py", "dllp_cnn3.py"]
KEY = ["sq_cnn.pt", "sq_cnn_r2.pt", "sq_cnn_hn.pt", "pu_marker_scores.json", "sup_llp_scores.json", "fork2_llpcal_mlp_iw5_scores.json",
       "sq_cnn_hits_r2_f.json", "dllp_cnn_val.npy", "dllp_cnn_scores.json", "dllp_cnn2_scores.json", "dllp_cnn3_scores.json", "preds_test_tta.json"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main(final, score, step):
    ps = open(os.path.join(HERE, "rebuild_final.ps1"), encoding="utf-8-sig").read()
    tail = ps[ps.index("# ===== 12/01 additions"):]
    scripts = []
    for m in re.finditer(r"& \$py (\S+\.py)", tail):
        if m.group(1) not in scripts:
            scripts.append(m.group(1))
    L = ["# final_package_1202 清單（SHA-256）— 最終檔 %s（Public %s）" % (final.replace(".json", "").split("_MH110_")[-1], score), "",
         "## 最終送審檔（= repro/rebuild_final.ps1 第 %s 步輸出）" % step, "%s *%s" % (sha(os.path.join(ROOT, final)), final), "",
         "## 第 34–%s 步呼叫的程式（work/，依腳本出現順序）" % step]
    L += ["%s *%s" % (sha(os.path.join(W, s)), s) for s in scripts if os.path.exists(os.path.join(W, s))]
    L += ["", "## 輔助模組（work/，被上面程式 import；dllp_cnn.py 只供選用重訓）"]
    L += ["%s *%s" % (sha(os.path.join(W, s)), s) for s in HELPERS if os.path.exists(os.path.join(W, s)) and s not in scripts]
    L += ["", "## 權重 / 關鍵中間檔（work/）"] + ["%s *%s" % (sha(os.path.join(W, s)), s) for s in KEY]
    L += ["", "## 重現腳本與工具（本資料夾 = repro/ 的副本）"]
    L += ["%s *%s" % (sha(os.path.join(PKG, s)), s) for s in ["rebuild_final.ps1", "REPRODUCE.md", "diff_summary.py", "make_cache.py", "make_manifest.py", "bag_inputs_step60.txt", "cache_extra.txt", "ENVIRONMENT.md"]
          if os.path.exists(os.path.join(PKG, s))]
    n = sum(1 for _ in open(os.path.join(PKG, "cache", "SHA256SUMS.txt"), encoding="utf-8"))
    L += ["", "## 跨機器快取（cache/，-UseCached 模式用）", "",
          "- 內容與 SHA：cache/SHA256SUMS.txt、cache/cache_index.csv（%d 個項目，含第 58 / 60 步的 DLLP-CNN 分數檔與第 60 步的 11 個鏈外批次實驗檔）" % n,
          "- 產生：repro/make_cache.py；差異摘要：repro/diff_summary.py；執行環境：ENVIRONMENT.md",
          "- 預設模式全部重算並逐步比 SHA；-UseCached 時神經網路 / 學習模型輸出不同或缺檔才用快取，最終送審檔永遠嚴格比對"]
    open(os.path.join(PKG, "MANIFEST.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("MANIFEST.md：程式 %d、快取 %d 項" % (len(scripts), n))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(o["final"], o["score"], o["step"])
