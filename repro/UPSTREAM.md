# 上游步驟：由影像與權重重新產生輸入檔，以及重新訓練各模型

`repro\rebuild_final.ps1` 的 61 步由已存檔的上游輸出開始。本文件說明這些上游輸出的產生方式、所需權重、重新執行的比對結果，以及各模型的訓練指令。

除另有說明外，指令均在套件的 `work\` 資料夾執行，`python` 指 `..\.venv\Scripts\python.exe`。執行前先設定：

```
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
```

## 1. 資料放置

| 資料 | 位置（套件根目錄下） | 用途 |
|---|---|---|
| 官方測試集 | `9_30_test_set\test\EO\image\`、`9_30_test_set\test\IR\image\`（各 696 張） | 所有推論與重建 |
| 官方訓練集 | `9_16_train_set\train\EO\`、`9_16_train_set\train\IR\` | 重新訓練、色盤與接縫門檻統計 |
| 官方訓練分組 | `SolarDefectDataset_supplement\train_groups.csv` | 場地分折 |
| PV-HSD-2025 | `external_data\AICUP_ext\PV-HSD-2025\` | 重新訓練熱斑偵測器與面板分類器 |
| Roboflow 兩個資料集、ThermoSolar-PV | `external_data\extradata\` | 重新訓練熱點偵測器 |
| 視覺語言模型權重 | `models\`；InternVL3.5-38B 放 `external_data\models\` | 重新評分 |
| Codex 子專案 | `codex_workdir\`（`models\`、`results\`） | palette-DG 與成對排序 |

資料集與模型的下載網址、授權列於競賽報告「捌」。路徑對照由 `work\ext_path.py` 與 `repro\codex_src_all\codex_paths.py` 處理，也可以環境變數 `AICUP_ROOT`、`CODEX_ROOT` 指定。

## 2. 由權重重新推論：指令與比對結果

`work\rebuild_upstream.py` 會依相依順序執行本節的主要指令並自動比對（README 第 5 節）。下表列出個別指令。單獨執行時，請先移走輸出檔：`geo_eo.py` 在輸出檔已存在時會直接讀取，不會重新推論。

2026-12-10 至 12-11 在原始電腦（RTX 5070 Ti、相同套件版本）將輸出寫到獨立資料夾，再與存檔比對。「相同」指檔案內容逐位元相同；「差異」欄列出最大絕對差與相關係數。

### 2.1 偵測外框

| 輸出 | 指令 | 權重 | 結果 |
|---|---|---|---|
| `preds_test_v2b.json`（EO、IR 偵測外框） | `python infer.py test out=preds_test_v2b.json` | `runs\EO`、`runs\IR` | 相同 |
| `hulls65_test_EO_all_L.json`（EO 面板，1280） | `python geo_eo.py set submission_TC_consq_best_eoL.json tmp.json run=EO_all_L` | `runs\EO_all_L` | 相同 |
| `hulls65_test_EO_all_L_f1600／f2560／f2880.json` | 同上，加 `imgsz_full=1600／2560／2880` | 同上 | 相同 |
| `hulls65_test_EO_all_L_t3v2_f1920／f2240.json` | 同上，加 `tiles=3 imgsz_full=1920／2240` | 同上 | 相同 |

### 2.2 面板分數（寫入 `preds_test_tta.json` 的欄位）

| 欄位 | 指令 | 權重 | 結果 |
|---|---|---|---|
| 面板清單與 `hot` | `python reclassify_hotspot.py preds_test_v2b.json`（信心 ≥ 0.3，重疊 IoU > 0.6 只留信心較高者；輸出為 `preds_test_v2b_2stage.json`） | `runs\hotspot_cls_all.pt` | 相同 |
| `hot_gbest8`（灰階 8 模型） | `python fold_ens.py all_sw_lr1aug_s0,…,all_sw_cslr1_s3 field=hot_gbest8` | `runs\hotspot_cls_all_sw_lr1aug_s0–3.pt`、`…_sw_cslr1_s0–3.pt` | 相同 |
| `hot_m30_4`（外擴 30%） | `python fold_ens.py all_sw_m30lr1aug_s0,…,s3 field=hot_m30_4` | `runs\hotspot_cls_all_sw_m30lr1aug_s0–3.pt` | 相同 |
| `an_knn`、`an_resid` | `python anomaly.py test cls=all_cnx` | `runs\hotspot_cls_all_cnx.pt` | 相同 |
| `hot_pdg`（palette-DG） | `python score_pdg.py` | `codex_workdir\models\pv_palette_dg\` | 相同 |
| `hot_cnx`（彩色 ConvNeXt） | `python reclassify_hotspot.py preds_test_v2b.json fold=all_cnx` 輸出的 `hot` | `runs\hotspot_cls_all_cnx.pt` | 相同 |
| `hot_consq_s0`、`hot_consq_s1`（共識分類器） | `python cons_score.py all_consq_s0 field=hot_consq_s0`（s1 同） | `runs\hotspot_cls_all_consq_s0.pt`、`_s1.pt` | 相同。改用逐張影像推論的 `fold_ens.py` 時，批次組成不同，最大差 0.0039／0.0043 |
| `vlm_*`、`vlm8_*`、`vlmI_*`、`vlmJ_*`、`q38_*`、`glm_*`、`mimo_*`、`g4_f`、`ivl38` | `python vlm_hotspot.py test preds_test_tta.json model=4b／8b／ivl／ivl14／q38／glm／mimo／g4／ivl38 field=… out=preds_test_tta.json`；切法見各 `tools\run_*.ps1` | Hugging Face 公開權重 | 未重新執行；分數已存檔 |
| 其餘 `hot_*`、`an_*`、`det_*`、`b_pdg*`（只作為選片模型的特徵，報告表 9） | `fold_ens.py <模型名稱> field=<欄位>`、`anomaly.py test cls=<模型名稱>`、`dino_anom.py`、`rpca_anom.py`、`ext_det_eval.py` 等 | `runs\hotspot_cls_all_*.pt`、`runs\pdg_all_s*.pt`、`runs\mvc_color_s*.pt`、`runs\ext_hot*_m\` | 未重新執行；分數已存檔 |

以重新推論的 `hot_cnx`、`hot_consq_s0`、`hot_consq_s1` 重算 `hot_consq`（兩者平均）與 `hot_ccq`（`hot_cnx` 與 `hot_consq` 的平均）後執行 `build_variant.py consq_best`，輸出與原檔逐位元相同。

### 2.3 外部模型分數

| 輸出 | 指令 | 權重 | 結果 |
|---|---|---|---|
| `conan_pvhsd_max_scores.json` | `python conan_pvhsd_test_score.py`（已含於 61 步腳本） | `repro\inputs\external\pvhsd\` | 相同 |
| `fork2_pvhsd_l11_max_scores.json` | `python fork2_det_pipeline.py test weights=<PV-HSD YOLO11l best.pt> tag=l11` | `external_data\AICUP_ext\PV-HSD-2025\runs\fork2_pvhsd_yolo11l_…\` | 相同 |
| `main_pvhsd_p2_max_scores.json` | `python main_p2_pipeline.py test` | 同上 `…yolo11m_p2_…_retry\` | 相同 |
| `fork2_musc_top5_scores.json` | `python fork2_musc.py test` | timm `vit_base_patch14_reg4_dinov2.lvd142m` | 相同 |
| `conan_hsa_r0_scores.json` | `python conan_hsa_score.py`（已含於 61 步腳本） | HSA 公開權重、timm DINOv3 ViT-B/16 | 由特徵快取計算：相同。由影像重新計算 DINOv3 特徵：最大差 0.0048（分數範圍 −3.3 至 13.5），等級相關 0.99999999；以此分數執行第 33 步，輸出逐位元相同 |
| `conan_pvpanel_all／v2_scores.json` | `conan_scripts\conan_pvpanel_train.py`、`conan_pvpanel_v2_train.py` | 見第 4 節 | 未重新執行；分數已存檔 |
| `dllp_cnn*_scores.json`、`dllp_cnn_val.npy` | `python dllp_cnn_infer.py ver=1 weights=runs/dllp_retrain/v1 out=…` | 見第 3.5 節 | 由重訓權重推論可完全重現重訓分數（最大差 0）；與比賽時分數的差異見第 3.5 節 |

### 2.4 三個基礎提交檔

| 輸出 | 指令 | 結果 |
|---|---|---|
| `submission_TC_consq_best_eoL.json` | `python build_variant.py consq_best` | 相同 |
| `submission_TC_consq_eoFixA.json` | `python eofixA_build.py` | 相同 |
| `submission_TC_gadq_eoFixA.json` | `python gadq_eofixA_build.py` | 相同 |
| `submission_pv_palette_dg_candidate.json` | `python ..\repro\codex_src_all\build_pv_palette_submission.py` | 相同 |
| `submission_pv_palette_dg_protected790_pool1400.json` | `python ..\repro\codex_src_all\build_pv_palette_protected790_submission.py` | 相同 |
| `preds_test_pv_palette_dg.json`（外擴 30% 的 palette-DG 分數，覆寫前一版；成對排序使用此版） | `python ..\repro\codex_src_all\build_pv_palette_context_submission.py` | 相同 |
| `submission_pv_palette_pairwise_bceckpt_c005_protected790_pool1400.json` | `python ..\repro\codex_src_all\build_pv_pairwise_bceckpt_submission.py`（由權重重新推論） | 提交檔相同；分數檔的模型機率最大差 0.021、平均差 0.0002，57% 的面板相同 |
| `submission_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json` | `python ..\repro\codex_src_all\build_pv_pairwise_bceckpt_blend_candidate.py 0.257 17 1400` | 使用存檔的成對排序分數時相同；使用重新推論的分數時，17 組替換中有 1 組不同，共 2 片面板 |

以上指令會覆寫同名檔案。若只想比對，請使用 `rebuild_upstream.py`，或先複製整個套件再執行。

## 3. 重新訓練

GPU 訓練不保證逐位元相同，重新訓練後選片邊界附近的面板會改變。最終提交檔使用的是套件內已存檔的權重與分數。

### 3.1 偵測模型

```
python prepare.py                                   # LabelMe → YOLO 格式，942／104 切分
python prepare_kfold.py                             # 依官方分組建立各折
python make_color_val.py                            # 以測試集色盤上色的訓練影像 → color_val\IR
python train.py IR 100                              # runs\IR：YOLO11m-seg 640
python train.py EO 60                               # runs\EO：YOLO11m-seg 1280（裂紋）
python train.py EO 40 data=all aug=base imgsz=1280 batch=2 model=yolo11l-seg.pt name=EO_all_L
python train_obb.py prep104 IR
python train_obb.py prep104 EO
python train_obb.py train104 IR name=IR_obb
python train_obb.py train IR data=datasets_obb\IR_v104\data.yaml name=IR_obb1024 imgsz=1024 batch=8 epochs=100
python train_obb.py train104 EO name=EO_obb epochs=40
python train_obb.py train EO data=datasets_obb\EO_v104\data.yaml name=EO_obb26  epochs=40 imgsz=1280 batch=2 weights=yolo26m-obb.pt
python train_obb.py train EO data=datasets_obb\EO_v104\data.yaml name=EO_obb26L epochs=40 imgsz=1280 batch=2 weights=yolo26l-obb.pt
```

各次訓練的完整參數見 `runs\<名稱>\args.yaml`，每輪的損失與指標見 `results.csv`。`EO` 曾中斷後續訓。

### 3.2 四角點回歸（`quad_refine.py`、`color_refine.py`）

以 PowerShell 設定環境變數後執行；每次換設定前先清除 `QR_S`、`QR_LR`、`QR_CLIP`、`QR_PSEUDO`、`QR_PSEUDO_VAL`、`QR_PSEUDO_SHIFT`。

| 權重 | 環境變數 | 指令 |
|---|---|---|
| `quad_EO.pt`、`quad_IR.pt` | — | `python quad_refine.py train mod=EO`（IR 同） |
| `quad_EO_s192.pt`、`quad_IR_s192.pt` | `QR_S=192` | `… mod=EO tag=_s192`（IR 同） |
| `quad_EO_s256.pt` | `QR_S=256` | `… mod=EO tag=_s256` |
| `quad_EO_sp.pt` | `QR_PSEUDO=FINAL_submission_colqSP5sol.json`、`QR_PSEUDO_VAL=pseudo_val_EO.json`、`QR_CLIP=1.0` | `… mod=EO tag=_sp` |
| `quad_EO_s192sp.pt`、`quad_EO_s256sp.pt` | 同上，加 `QR_LR=1.5e-4` 與 `QR_S=192`／`256` | `… mod=EO tag=_s192sp`／`_s256sp` |
| `quad_IR_sp.pt`、`quad_IR_s192sp.pt`、`quad_IR_s256sp.pt` | `QR_PSEUDO=FINAL_submission_EOsp.json`、`QR_PSEUDO_VAL=pseudo_val_IR.json`、`QR_LR=1.5e-4`、`QR_CLIP=1.0`；192／256 另設 `QR_S` | `… mod=IR tag=_sp`／`_s192sp`／`_s256sp` |
| `colq.pt`、`colq_s192.pt`、`colq_s256.pt` | 192／256 設 `QR_S` | `python color_refine.py train tag=`／`_s192`／`_s256` |
| `colq_sp.pt`、`colq_s192sp.pt`、`colq_s256sp.pt`、`colq_s160sp.pt`、`colq_s224sp.pt` | `QR_PSEUDO=FINAL_submission_colqS3.json`、`QR_PSEUDO_SHIFT=-0.473,-0.545`；160、224、256 加 `QR_LR=1.5e-4` | `python color_refine.py train tag=_sp` 等 |

留出影像的偽標籤由 `python quad_refine.py pseudoval mod=EO spec=,_s192,_s256 out=pseudo_val_EO.json`、`… mod=IR spec=,_s192 out=pseudo_val_IR.json` 產生。完整排程見 `eo_sp_queue.ps1`、`ir_sp_queue.ps1`、`sp2_queue.ps1`；每輪的訓練與驗證誤差見 `runs\quad_*.log`、`runs\colq*.log`。

### 3.3 面板分類器

```
$env:HOTSPOT_AUG = "blur,shift"
python hotspot_cls.py train fold=all seed=0 name=all_sw_lr1aug_s0 "arch=timm:convnext_tiny.fb_in22k_ft_in1k" lr=1e-4   # seed 0–3
python hotspot_cls.py train fold=all seed=0 name=all_sw_cslr1_s0 arch=convnext_small lr=1e-4                            # seed 0–3
Remove-Item Env:HOTSPOT_AUG
python hotspot_cls.py train fold=all name=all                                                                          # ResNet-18
python hotspot_cls.py train fold=all arch=convnext_tiny name=all_cnx                                                   # 彩色 ConvNeXt
python consensus_cls.py fields=hot_cnx,vlm_avg,vlm8_avg,vlmI_avg3,q38_avg3 arch=convnext_tiny seed=0 name=all_consq_s0 field=hot_consq_s0 mode=all   # seed 0、1
python ..\repro\codex_src_all\train_pv_palette_dg.py cache
python ..\repro\codex_src_all\train_pv_palette_dg.py cv
python ..\repro\codex_src_all\train_pv_palette_dg.py final
python ..\repro\codex_src_all\train_pv_palette_context_dg.py cache                                                  # 外擴 30%，設定同上
python ..\repro\codex_src_all\train_pv_palette_context_dg.py final
python ..\repro\codex_src_all\train_pv_pairwise_bceckpt_final.py
```

### 3.4 外部資料模型

```
python pvhsd_hotspot_model\run_experiment.py          # PV-HSD YOLO11m
python pvhsd_hotspot_model\run_p2_experiment.py       # PV-HSD YOLO11m-P2
python ext_yolo_prep.py ; python ext_det_train.py name=ext_hot_m  model=yolo11m epochs=40 batch=16
python ext_yolo_prep2.py; python ext_yolo_prep3.py
python ext_det_train.py name=ext_hot3_m model=yolo11m epochs=40 batch=16 data=yolo_hot3
python conan_pv_panels.py; python conan_pv_crops.py   # PV-HSD 面板切圖
```

YOLO11l 版本使用 `run_experiment.py` 的相同設定，批次改為 4。面板分類器的訓練程式為 `conan_scripts\conan_pvpanel_train.py`（第 1 版）與 `conan_pvpanel_v2_train.py`（第 2 版）。

### 3.5 偽彩色選片模型

方框偵測、PU 學習、監督式模型、LLP 與校準 MLP 在 61 步腳本內即時訓練（方框 CNN 除外），使用 CPU 與固定亂數種子，結果逐位元相同。

```
python sq_cnn.py                                                          # 方框 CNN 第 1 輪 → sq_cnn.pt
python sq_dedup.py                                                        # 第 1 輪偵測結果去重 → sq_pos_r2.json（192 個正例）
python sq_cnn.py pos=sq_pos_r2.json out=sq_cnn_hits_r2.json tag=_r2       # 第 2 輪 → sq_cnn_r2.pt
python sq_cnn.py pos=sq_pos_r2.json hardneg=sq_hardneg_r2.json out=sq_cnn_hits_hn.json tag=_hn   # 困難負例版 → sq_cnn_hn.pt
New-Item -ItemType Directory -Force runs\dllp_retrain | Out-Null
$env:DLLP_SAVE = "runs/dllp_retrain/v1val"; python dllp_cnn.py  mode=val   # 留出版（3 種子）
$env:DLLP_SAVE = "runs/dllp_retrain/v1";    python dllp_cnn.py  mode=fit   # 第 1 版（5 種子）
$env:DLLP_SAVE = "runs/dllp_retrain/v2";    python dllp_cnn2.py mode=fit2  # 第 2 版（5 種子）
$env:DLLP_SAVE = "runs/dllp_retrain/v3";    python dllp_cnn3.py mode=fit   # 第 3 版（6 種子）
```

DLLP-CNN 在比賽期間只保存分數，沒有保存權重。`runs\dllp_retrain\` 內的權重是 2026-12-10 以相同程式、資料與種子重新訓練所得。

重訓分數存於 `runs\dllp_retrain\scores\`，與比賽時存檔分數的比較如下（16,377 片偽彩色面板；重疊片數以 `python dllp_retrain_compare.py scores old=<存檔資料夾> new=<重訓資料夾>` 計算）：

| 版本 | 等級相關 | 平均絕對差 | 加入前 10／40／60 名重疊 | 移除前 10／20／30 名重疊 |
|---|---|---|---|---|
| 留出版 | 0.929 | 0.013 | 8／35／52 | 9／16／26 |
| 第 1 版 | 0.942 | 0.010 | 9／36／59 | 9／18／25 |
| 第 2 版 | 0.927 | 0.019 | 8／30／46 | 5／13／21 |
| 第 3 版 | 0.967 | 0.017 | 6／34／49 | 6／15／23 |

留出版對 10 個未見批次的等級相關為 0.782（比賽時為 0.745）。以重訓分數重新執行第 58 至 61 步，得到的提交檔與最終檔相差 38 片面板（19 片改為 hotspot、19 片改為 solar_panel），外框與其他類別相同。改用存檔分數執行相同指令，則得到與最終檔逐位元相同的結果。

## 4. 未附或無法重新產生的部分

| 項目 | 說明 |
|---|---|
| 視覺語言模型權重 | 均為公開模型，檔案合計超過 200 GB，未附於套件；評分結果已存於 `preds_test_tta.json` |
| PV-HSD 面板分類器權重（第 1、2 版，共 6 個） | 於遠端主機訓練，該主機目前無法連線；套件附訓練程式與分數檔 |
| Qwen3-VL-4B 的 LoRA 權重（`vlm_ft`、`vlm_ft2` 兩個特徵） | 已刪除；訓練程式為 `vlm_lora.py`，分數已存檔 |
| DLLP-CNN 原始權重 | 見第 3.5 節 |
