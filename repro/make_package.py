# -*- coding: utf-8 -*-
r"""重現打包清單 / 打包工具（10/28 建立；12/09 fork 擴充為最終跨機器套件 = rebuild_final.ps1 第 1–61 步）。

A 層（必備，最終檔逐位元重建，已實測）：
  - 10/28 起的固定清單：第 1–27 步的程式、輸入檔、分類器 / 四角點權重、預訓練骨幹快取、測試影像
  - 12/09 起：repro\package_inputs_1209.txt —— 第 1–61 步實際讀到的專案內檔案（程式、輔助模組、權重、分數檔、批次檔…），
    由開檔記錄產生（repro\audit_site\sitecustomize.py 記錄每個 Python 行程，含子行程開過的檔；只收「先讀、不是重現鏈自己先寫出」的檔）
  - repro\ 腳本與工具、repro\codex_src、final_package_1202\cache（-UseCached 參考快取）、套件根目錄的說明文件與送審副本
B / C 層（選用，重新產生上游輸入）：只列出路徑與大小（檔案很大，預設不算 SHA）。
用法：
  python repro\make_package.py fromlog=<開檔記錄.tsv>     由開檔記錄重產 repro\package_inputs_1209.txt（列出專案外被讀的檔供檢查）
  python repro\make_package.py                           產生 repro\MANIFEST_A.csv（A 層：套件內路徑、位元組、SHA-256）與 repro\MANIFEST_upstream.csv
  python repro\make_package.py copy=D:\AICUP_final_package_1204
                                                         另外把 A 層檔案複製到該資料夾（保留相對路徑；MANIFEST_A.csv 也放進去），
                                                         之後在那裡執行 repro\verify_package.ps1 -Audit 或 repro\rebuild_final.ps1 -UseCached
"""
import csv, glob, hashlib, os, re, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = os.path.expanduser("~")
FINAL = ("submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10_HD2130RM4"
         "_CALBOT10_M40_MP40_MSMALL_MH110_CNNADD10_CNNRM10_SEGB_R1120_ENSA0R30_RA20.json")   # Public 0.9289086，SHA 7D07A03A…

W = "work"
A_CODE = [os.path.join(W, f) for f in (
    "fg_build.py", "strip_feat.py", "text_strip.py", "orient_rescore.py", "orient_add.py", "dense_tracks.py",
    "dense_track_fix.py", "crack_fix.py", "ir_grid_fix.py", "artifact_fix.py", "merge_fix.py", "overlap_fix.py", "quad_refine.py", "quad_apply.py", "dense_regrid.py", "color_refine.py", "color_sim_lut.npz", "color_calib.py", "edge_bias.py", "offset_probe.py", "close_repair.py", "eo_frag.py", "class_mix.py", "gray_swap.py", "clip_build.py", "restore_keys.py", "make_test_kinds.py", "seam_calib.py", "auto_chain.py", "garble_scan.py", "garble_fix.py", "grid_rebuild.py", "lattice_audit.py", "split_doubles.py", "remove_frags.py", "merge_halves.py", "split_seam.py", "fill_holes.py", "uncovered_fill.py", "box_anomaly_scan.py", "bg_fp_remove.py", "split_edge_doubles.py", "strip_regroup.py", "edge_share.py", "grid_smooth.py", "p790_quota.py", "pdg_blend.py", "screen.py", "mix_scores.py", "select_color.py",
    "hotspot_cls.py", "ir_color.py", "official_metric.py", "gray_val.py", "palette.npy")] + [
    os.path.join("repro", "codex_src", f) for f in ("fg_refine.py", "build_fg_refined_submission.py", "simulate_color_mask_shift.py", "geom_fg_refine_val.py", "tiou_metric.py")] + [
    os.path.join("repro", f) for f in ("rebuild_final.ps1", "verify_package.ps1", "make_steps.py",
                                       "requirements_freeze.txt", "make_package.py", "compare_submission.py", "run_audited.py",
                                       os.path.join("expected", "FINAL_submission_AUTO.json"))]
# 12/09：第 28–61 步新增的 repro 工具（跨機器模式、清單、快取、稽核）與第 34–61 步呼叫的程式（MANIFEST.md 的清單 + cnn_readd_build.py；
# 其餘實際讀到的檔由 package_inputs_1209.txt 補齊）
A_CODE += [os.path.join("repro", f) for f in (
    "diff_summary.py", "make_cache.py", "make_manifest.py", "bag_inputs_step60.txt", "cache_extra.txt", "package_inputs_1209.txt",
    os.path.join("audit_site", "sitecustomize.py"))]
A_CODE += [os.path.join(W, f) for f in sorted(set(re.findall(r"& \$py (\S+\.py)", open(os.path.join(ROOT, "repro", "rebuild_final.ps1"), encoding="utf-8-sig").read())))
                                    if os.path.isfile(os.path.join(ROOT, W, f))]   # 重現腳本第 1–61 步呼叫的全部程式
A_CODE += [os.path.join(W, f) for f in (   # 輔助模組（被上面程式 import；dllp_cnn*.py 只供選用重訓）
    "ext_path.py", "color_base.py", "fs_eval.py", "syn_eval.py", "fork2_llp_cal.py", "dt_feats.py", "dllp.py", "dllp_cnn.py", "dllp_cnn2.py", "dllp_cnn3.py", "report_fig_arch.py", "report_fig_arch2.py",
    "report_fig_arch_drawio.py")]   # report_fig_arch*.py：技術報告架構圖（第 1 版 png / pdf、第 2 版 fig_architecture_v2、draw.io 可編輯版）
A_INPUTS = [
    os.path.join("repro", "inputs", "submission_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json"),
    "submission_TC_consq_eoFixA.json", "submission_TC_gadq_eoFixA.json",
    os.path.join(W, "reasons_TC.json"), os.path.join(W, "preds_test_tta.json"), os.path.join(W, "mv_pairs_gray_dense.json"),
    "submission_TC_consq_best_eoL.json",          # rebuild_upstream.py 的比對用存檔（61 步不讀取）
    os.path.join(W, "seam_fragfix_calib.json"),   # 第 31 步門檻；訓練集與 color_val 齊全時腳本會重算
    os.path.join(W, "seam_calib.json")]   # 11/21 接縫門檻（seam_calib.py 從訓練 GT 算出，逐位元可重現；重算需 C 層訓練資料 + work/color_val）
# 12/09：第 34–61 步的權重 / 分數輸入（GPU 訓練不逐位元，鏈內讀已存檔）
A_INPUTS += [os.path.join(W, f) for f in (
    "sq_cnn.pt", "sq_cnn_r2.pt", "sq_cnn_hn.pt", "dllp_cnn_val.npy", "dllp_cnn_scores.json", "dllp_cnn2_scores.json", "dllp_cnn3_scores.json")]
A_WEIGHTS = [os.path.join(W, "runs", "hotspot_cls_all_%s_s%d.%s" % (m, s, ext))
             for m in ("sw_lr1aug", "sw_cslr1") for s in range(4) for ext in ("pt", "arch")] + [
    os.path.join(W, "runs", "quad_IR.pt"), os.path.join(W, "runs", "quad_EO.pt"),
    os.path.join(W, "runs", "quad_IR_s192.pt"), os.path.join(W, "runs", "quad_EO_s192.pt"),
    os.path.join(W, "runs", "quad_EO_s256.pt"),   # 四角點修正（quad_refine.py；載入時不需預訓練權重）
    os.path.join(W, "runs", "colq.pt"), os.path.join(W, "runs", "colq_s192.pt"), os.path.join(W, "runs", "colq_s256.pt"),   # 彩色專用四角點修正（color_refine.py）
    os.path.join(W, "runs", "colq_sp.pt"), os.path.join(W, "runs", "colq_s192sp.pt"), os.path.join(W, "runs", "colq_s256sp.pt"),
    os.path.join(W, "runs", "colq_s160sp.pt"), os.path.join(W, "runs", "colq_s224sp.pt"),   # 真實彩色自我訓練（偽標註 FINAL_submission_colqS3.json）
    os.path.join(W, "runs", "quad_EO_sp.pt"), os.path.join(W, "runs", "quad_EO_s192sp.pt"),
    os.path.join(W, "runs", "quad_EO_s256sp.pt"),   # EO 自我訓練（偽標註 FINAL_submission_colqSP5sol.json + pseudo_val_EO.json）
    os.path.join(W, "runs", "quad_IR_sp.pt"), os.path.join(W, "runs", "quad_IR_s192sp.pt"),
    os.path.join(W, "runs", "quad_IR_s256sp.pt")]   # 灰階 IR 自我訓練（偽標註 FINAL_submission_EOsp.json 灰階部分 + pseudo_val_IR.json）
# 預訓練骨幹（build_model 用 pretrained=True 建立後才載入我們的權重）；放在打包資料夾的 cache/ 下即可離線
A_CACHE = {
    os.path.join("cache", "huggingface", "hub", "models--timm--convnext_tiny.fb_in22k_ft_in1k"):
        os.path.join(HOME, ".cache", "huggingface", "hub", "models--timm--convnext_tiny.fb_in22k_ft_in1k"),
    os.path.join("cache", "torch", "hub", "checkpoints", "convnext_small-0c510722.pth"):
        os.path.join(HOME, ".cache", "torch", "hub", "checkpoints", "convnext_small-0c510722.pth"),
}
# 12/10：重現鏈會讀、但開發機上放在專案外的輸入（套件內位置 -> 開發機位置；程式由 work\\ext_path.py 與 rebuild_final.ps1 的 ExtPath 優先讀套件內）
_E = os.path.join("repro", "inputs", "external")
A_EXT = {
    os.path.join(_E, "pvhsd", "pvhsd_local_hotspot_yolo11m_1024_group20_aug1.pt"):
        r"D:\AICUP_ext\PV-HSD-2025\runs\pvhsd_local_hotspot_yolo11m_1024_group20_aug1\weights\best.pt",
    os.path.join(_E, "thermal-pv-hotspots-assimilation", "maps"): r"D:\AICUP_ext\thermal-pv-hotspots-assimilation\maps",
    os.path.join(_E, "codex_results", "submission_TC_fg_multiview_trackmean.json"):
        r"D:\codextaiyang\results\submission_TC_fg_multiview_trackmean.json",
    os.path.join(_E, "codex_results", "FINAL_submission_fg_col0.5t_gadq_pvhsd_p1_g04_13swap.json"):
        r"D:\codextaiyang\results\FINAL_submission_fg_col0.5t_gadq_pvhsd_p1_g04_13swap.json",
}
A_DATA = [os.path.join("9_30_test_set")]
# 12/09：整個資料夾放入（排除 __pycache__ / .pyc）
A_DIRS = [os.path.join("repro", "codex_src"), os.path.join("final_package_1202", "cache")]
LIST_1209 = os.path.join(ROOT, "repro", "package_inputs_1209.txt")
# 12/10：主辦單位報告規格第柒節要求的訓練程式、設定檔、自製資料、上游模型權重
A_TRAIN = ["work/*.py", "work/*.ps1", "work/tools/*.py", "work/tools/*.ps1", "work/conan_scripts/*.py", "work/pvhsd_hotspot_model/*.py", "work/pvhsd_hotspot_model/*.yaml",
           "repro/codex_src_all/*", "repro/cnn_retrain.py", "repro/make_zip.py", "repro/README_package.md", "repro/UPSTREAM.md",
           "author-kit_1012/*"]
# 12/10：競賽報告、報告引用的圖與量測結果、上傳成績表
A_REPORT = ["report/timing.json", "report/eval_val.json", "report/fig1_inference.*", "report/fig2_training.*", "report/fig4_success.png",
            "report/fig5_failure.png", "report/fig_architecture_v2_report.*", "work/private_1201.md", "work/private_1201.json"]
A_CONFIG = ["work/datasets/*/data.yaml", "work/datasets_all/*/*.yaml", "work/datasets_all/*/*.txt", "work/datasets_obb/*/*.yaml", "work/val_ids.txt", "work/thresholds.json",
            "work/runs/IR/args.yaml", "work/runs/IR/results.csv", "work/runs/EO/args.yaml", "work/runs/EO/results.csv", "work/runs/EO_all_L/args.yaml", "work/runs/EO_all_L/results.csv",
            "work/runs/*_obb*/args.yaml", "work/runs/*_obb*/results.csv", "work/runs/ext_hot*_m/args.yaml", "work/runs/ext_hot*_m/results.csv",
            "work/runs/quad_*.log", "work/runs/colq*.log"]
# 自製資料 / 偽標籤 / B 層中間檔（重新訓練或重建上游輸入才需要）
A_PSEUDO = ["work/sq_pos_r2.json", "work/sq_hardneg_r2.json", "work/pseudo_val_EO.json", "work/pseudo_val_IR.json", "work/color_val/**/*", "work/preds_test_v2b.json", "work/hulls65_test_EO_all_L.json",
            "work/hulls65_test_EO_all_L_t3v2_f*.json", "work/hulls65_test_EO_all_L_f1600.json", "work/hulls65_test_EO_all_L_f2560.json", "work/hulls65_test_EO_all_L_f2880.json", "work/split_bottom_halves.json", "work/side_vlm_fs.json", "SolarDefectDataset_supplement/train_groups.csv"]
# 上游模型權重：產生存檔分數 / 上游預測的模型（重現鏈第 1–61 步不載入；分開壓成另一個 zip）
A_UPW = ["work/runs/IR/weights/best.pt", "work/runs/EO/weights/best.pt", "work/runs/EO_all_L/weights/best.pt", "work/runs/ext_hot_m/weights/best.pt", "work/runs/ext_hot3_m/weights/best.pt",
         "work/runs/hotspot_cls_all*.pt", "work/runs/hotspot_cls_all*.arch", "work/runs/hotspot_cls_color.pt", "work/runs/pdg_all_s*.pt", "work/runs/mvc_color_s*.pt"]
_U = os.path.join("external_data", "AICUP_ext", "PV-HSD-2025")
A_UPEXT = {
    os.path.join(_U, "runs", "fork2_pvhsd_yolo11l_1024_group20_aug1", "weights", "best.pt"): r"D:\AICUP_ext\PV-HSD-2025\runs\fork2_pvhsd_yolo11l_1024_group20_aug1\weights\best.pt",
    os.path.join(_U, "runs", "pvhsd_local_hotspot_yolo11m_p2_1024_group20_aug1_retry", "weights", "best.pt"): r"D:\AICUP_ext\PV-HSD-2025\runs\pvhsd_local_hotspot_yolo11m_p2_1024_group20_aug1_retry\weights\best.pt",
    os.path.join("work", "runs", "dllp_retrain"): r"D:\AICUP_ext\dllp_retrain_1210",   # 12/10 以相同程式與種子重訓的 DLLP-CNN 權重（v1val 3、v1 5、v2 5、v3 6）與分數
    os.path.join(_U, "group_split_summary.json"): r"D:\AICUP_ext\PV-HSD-2025\group_split_summary.json",
}
# Codex 基礎檔的模型與存檔分數（程式在 repro/codex_src_all，根目錄見 codex_paths.py）
_C = "codex_workdir"
for _m in ("pv_palette_dg", "pv_palette_context_dg", "pv_pairwise_bceckpt_final"):
    for _f in sorted(glob.glob(os.path.join(r"D:\codextaiyang\models", _m, "*_all_s*.pt"))):
        A_UPEXT[os.path.join(_C, "models", _m, os.path.basename(_f))] = _f
A_CODEX = {os.path.join(_C, "results", _f): os.path.join(r"D:\codextaiyang\results", _f) for _f in (
    "submission_pv_palette_dg_candidate.json", "preds_test_pv_palette_dg.json", "preds_test_pv_palette_incumbent_oldmodel.json",
    "submission_pv_palette_dg_protected790_pool1400.json", "preds_test_pv_pairwise_bceckpt_c005.json",
    "submission_pv_palette_pairwise_bceckpt_c005_protected790_pool1400.json", "pv_pairwise_bceckpt_partial_swap_sweep_oof.json",
    "pv_palette_dg_final_training.json", "pv_palette_dg_cv.json")}
for _k, _n in (("yolo11m", "args.yaml"), ("yolo11m", "results.csv")):
    A_UPEXT[os.path.join(_U, "runs", "pvhsd_local_hotspot_yolo11m_1024_group20_aug1", _n)] = r"D:\AICUP_ext\PV-HSD-2025\runs\pvhsd_local_hotspot_yolo11m_1024_group20_aug1\\"[:-1] + _n
A_EXT[os.path.join(_E, "geom_val_raw.pkl")] = r"D:\codextaiyang\cache\geom_val_raw.pkl"   # 留出驗證圖的原始偵測（只有驗證指令會讀）


def globbed(pats):
    for pat in pats:
        for f in sorted(glob.glob(os.path.join(ROOT, *pat.split("/")), recursive=True)):
            if os.path.isfile(f) and "__pycache__" not in f and not f.endswith(".pyc") and ".bak" not in os.path.basename(f):
                yield os.path.relpath(f, ROOT), f


# 12/09：套件根目錄的說明文件與送審副本（套件內名稱 -> 專案內來源）；不存在的先略過（主線的技術報告 / 方法總整理完成後再放）
DOCS = {
    "README.md": os.path.join("repro", "README_package.md"), "REPRODUCE.md": os.path.join("repro", "STEPS.md"),
    "ENVIRONMENT.md": os.path.join("final_package_1202", "ENVIRONMENT.md"),
    "requirements.txt": os.path.join("repro", "requirements_freeze.txt"), "UPSTREAM.md": os.path.join("repro", "UPSTREAM.md"),
    os.path.join("final_submission", FINAL): FINAL,
}

UPSTREAM = [  # (層, 用途, 路徑)
    ("B", "IR / EO 偵測外框（points_v2：IR 最小外接矩形 ×1.02、EO 凸包）", os.path.join(W, "preds_test_v2b.json")),
    ("B", "各類別信心門檻", os.path.join(W, "thresholds.json")),
    ("B", "EO 面板外框快取（EO_all_L，1280，geo_eo.py set）", os.path.join(W, "hulls65_test_EO_all_L.json")),
    ("B", "EO 結構修正用外框（EO_all_L，1920 + 3×3 切塊）", os.path.join(W, "hulls65_test_EO_all_L_t3v2_f1920.json")),
    ("B", "主版本彩色選片（含 mix 分數）", os.path.join(W, "preds_test_selTC_consq_best.json")),
    ("B", "Codex 程式（palette-DG、保護換片、成對排序、前景裁切）", os.path.join("repro", "codex_src_all")),
    ("B", "Codex 結果與分數檔", r"D:\codextaiyang\results"),
    ("C", "YOLO IR 面板 / hotspot（YOLO11m-seg 640）", os.path.join(W, "runs", "IR", "weights", "best.pt")),
    ("C", "YOLO EO 面板 / crack（YOLO11m-seg 1280）", os.path.join(W, "runs", "EO", "weights", "best.pt")),
    ("C", "YOLO EO 面板主模型（YOLO11l-seg 1280，全資料）", os.path.join(W, "runs", "EO_all_L", "weights", "best.pt")),
    ("C", "彩色 ConvNeXt 分類器 hot_cnx", os.path.join(W, "runs", "hotspot_cls_all_cnx.pt")),
    ("C", "彩色共識分類器 hot_consq（2 seed）", os.path.join(W, "runs", "hotspot_cls_all_consq_s0.pt")),
    ("C", "彩色共識分類器 hot_consq（2 seed）", os.path.join(W, "runs", "hotspot_cls_all_consq_s1.pt")),
] + [("C", "灰階外擴 30%% 分類器 hot_m30_4（seed %d）" % s, os.path.join(W, "runs", "hotspot_cls_all_sw_m30lr1aug_s%d.pt" % s))
      for s in range(4)] + [
    ("C", "VLM Qwen3-VL-4B（vlm_avg）", os.path.join("models", "Qwen3-VL-4B-Instruct")),
    ("C", "VLM Qwen3.8-27B（q38_avg3）", os.path.join("models", "Qwen3.8-27B")),
    ("C", "Codex palette-DG 模型（hot_pdg）", r"D:\codextaiyang\models\pv_palette_dg"),
    ("C", "Codex 成對排序模型", r"D:\codextaiyang\models\pv_pairwise_bceckpt_final"),
    ("C", "訓練資料（重新訓練才需要）", "9_16_train_set"),
    ("C", "訓練 IR 偽彩色版（make_color_ir.py，亂數種子 0；seam_calib.py 重算彩色門檻用）", os.path.join(W, "color_val")),
    ("C", "訓練場景分組（重新訓練才需要）", os.path.join("SolarDefectDataset_supplement", "train_groups.csv")),
    ("C", "EO 自我訓練的留出驗證圖偽標註（老師 128/192/256；quad_refine.py pseudoval，重新訓練才需要）", os.path.join(W, "pseudo_val_EO.json")),
    ("C", "灰階 IR 自我訓練的留出驗證圖偽標註（老師 128/192；quad_refine.py pseudoval，重新訓練才需要）", os.path.join(W, "pseudo_val_IR.json")),
    ("C", "DLLP-CNN 第 1–3 版重新訓練（GPU 不逐位元；鏈內讀已存分數檔）", os.path.join(W, "dllp_cnn.py")),
]


def files_under(rel_or_abs):
    p = rel_or_abs if os.path.isabs(rel_or_abs) else os.path.join(ROOT, rel_or_abs)
    if os.path.isfile(p):
        return [p]
    return sorted(f for f in glob.glob(os.path.join(p, "**", "*"), recursive=True)
                  if os.path.isfile(f) and "__pycache__" not in f and not f.endswith(".pyc"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()


def true_case(p):
    """開檔記錄是 normcase（小寫）路徑；還原成磁碟上的實際大小寫（仍須在 ROOT 下）。"""
    r = os.path.realpath(p)
    return r if os.path.normcase(r) == os.path.normcase(p) else p


def from_log(log):
    """由開檔記錄（R/W/M/S <tab> pid <tab> 程式 <tab> 路徑）產生 package_inputs_1209.txt。
    收：專案內「第一次存取是讀」的檔 + 匯入的模組 / 主程式；不收：.pyc、重現鏈自己先寫出的檔、
    根目錄上由 EnsureRoot 從 repro_out 補回的同名檔（重現時會自動補）、不存在的路徑。"""
    first, mods, ro_written = {}, set(), set()
    # 重現腳本自己用 Copy-Item 寫出的根目錄檔（PowerShell 寫的檔不在 Python 開檔記錄裡）→ 不是輸入
    ps = open(os.path.join(ROOT, "repro", "rebuild_final.ps1"), encoding="utf-8-sig").read()
    ro_written |= {os.path.normcase(x) for x in re.findall(r'Copy-Item .+? \(Join-Path \$root "([^"$]+)"\) -Force', ps)}
    root = os.path.normcase(ROOT) + os.sep
    ro = os.path.normcase(os.path.join(ROOT, "repro_out")) + os.sep
    for line in open(log, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t", 3)
        if len(parts) < 4:
            continue
        k, _pid, _script, p = parts
        if k in ("R", "W"):
            first.setdefault(p, k)
            if k == "W" and p.startswith(ro):
                ro_written.add(os.path.basename(p))
        else:
            mods.add(p)
    keep, outside, skipped = set(), set(), 0
    for p in [p for p, k in first.items() if k == "R"] + sorted(mods):
        if p.endswith(".pyc") or not os.path.isfile(p):
            continue
        if not p.startswith(root):
            outside.add(true_case(p)); continue
        rel = os.path.relpath(true_case(p), ROOT)
        if rel.startswith("repro_out" + os.sep) or (os.sep not in rel and os.path.basename(p) in ro_written):
            skipped += 1; continue
        keep.add(rel)
    with open(LIST_1209, "w", encoding="utf-8", newline="\n") as f:
        f.write("# 第 1–61 步實際讀到的專案內檔案（%s 由開檔記錄產生；make_package.py fromlog=）\n" % "12/09")
        f.writelines(r + "\n" for r in sorted(keep))
    print("package_inputs_1209.txt：%d 個檔（略過 EnsureRoot 會補回的根目錄檔 %d 個）" % (len(keep), skipped))
    print("專案外被讀的檔（%d）：" % len(outside))
    for p in sorted(outside):
        print("   " + p)


def a_layer():
    """[(打包內相對路徑, 來源絕對路徑, 分組)]，同一個套件內路徑只出現一次"""
    out, seen = [], set()

    def add(rel, src, group):
        if rel.lower() not in seen:
            seen.add(rel.lower()); out.append((rel, src, group))

    listed = [l.strip() for l in open(LIST_1209, encoding="utf-8") if l.strip() and not l.startswith("#")] if os.path.exists(LIST_1209) else []
    for group, items in (("code", A_CODE), ("inputs", A_INPUTS), ("weights", A_WEIGHTS), ("data", A_DATA), ("log1209", listed), ("dirs", A_DIRS)):
        for rel in items:
            for f in files_under(rel):
                add(os.path.relpath(f, ROOT), f, group)
    for rel, src in list(A_EXT.items()) + list(A_CACHE.items()):
        for f in files_under(src):
            add(os.path.join(rel, os.path.relpath(f, src)) if os.path.isdir(src) else rel, f, "cache")
    for group, pats in (("train", A_TRAIN), ("report", A_REPORT), ("config", A_CONFIG), ("pseudo", A_PSEUDO), ("upweights", A_UPW)):
        for rel, f in globbed(pats):
            add(rel, f, group)
    for rel, src in A_CODEX.items():
        add(rel, src, "pseudo")
    for rel, src in A_UPEXT.items():
        for f in files_under(src):
            add(os.path.join(rel, os.path.relpath(f, src)) if os.path.isdir(src) else rel, f, "upweights")
    for rel, src in DOCS.items():
        s = os.path.join(ROOT, src)
        if os.path.isfile(s):
            add(rel, s, "docs")
    return out


def main(copy_to=None):
    rows, missing, tot = [], [], {}
    for rel, src, group in a_layer():
        if not os.path.exists(src):
            missing.append(rel); continue
        size = os.path.getsize(src)
        rows.append((group, rel, size, sha256(src)))
        tot[group] = tot.get(group, 0) + size
        if copy_to:
            dst = os.path.join(copy_to, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
    for rel in A_CODE + A_INPUTS + A_WEIGHTS:
        if not os.path.exists(os.path.join(ROOT, rel)):
            missing.append(rel)
    for rel, src in DOCS.items():
        if not os.path.exists(os.path.join(ROOT, src)):
            missing.append(rel + "（說明文件，尚未產生）")
    man = os.path.join(ROOT, "repro", "MANIFEST_A.csv")
    with open(man, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["group", "path", "bytes", "sha256"]); w.writerows(rows)
    up = []
    for layer, use, rel in UPSTREAM:
        fs = files_under(rel)
        up.append((layer, use, rel, len(fs), sum(os.path.getsize(x) for x in fs)))
    with open(os.path.join(ROOT, "repro", "MANIFEST_upstream.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["layer", "use", "path", "files", "bytes"]); w.writerows(up)
    print("A 層：%d 個檔案，合計 %.2f GB" % (len(rows), sum(tot.values()) / 2 ** 30))
    for g, b in tot.items():
        print("   %-8s %8.1f MB" % (g, b / 2 ** 20))
    print("缺檔：%s" % (sorted(set(missing)) or "無"))
    print("上游（B / C 層）：")
    for layer, use, rel, n, b in up:
        print("   %s  %-40s %6d 檔 %9.1f MB  %s" % (layer, use[:40], n, b / 2 ** 20, rel))
    if copy_to:
        for name in ("MANIFEST_A.csv", "MANIFEST_upstream.csv"):
            shutil.copy2(os.path.join(ROOT, "repro", name), os.path.join(copy_to, "repro", name))
        print("已複製到 %s（在該資料夾執行 repro\\verify_package.ps1 -Audit 或 repro\\rebuild_final.ps1 -UseCached）" % copy_to)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    if "fromlog" in o:
        from_log(o["fromlog"])
    else:
        main(o.get("copy"))
