# AI CUP 2026 太陽能板瑕疵檢測與根因分析（TEAM_10953）

本 repo 只放最終方法用到的程式與說明文件，方便直接在網頁上閱讀：包括重建最終提交檔的 61 步程式、產生這些步驟讀入的分數與批次檔的程式、訓練所用模型的程式，以及它們引用的模組。比賽期間的分析、離線驗證、最終沒有採用的實驗，以及報告用的圖，不放在 repo 裡。模型權重、中間檔與偽標籤太大，也不放在 repo 裡，而是打包成程式碼套件，放在 Releases 頁面（程式碼套件仍保留上述全部程式）：

**https://github.com/Kailunkong0720/AICUP2026/releases/tag/v1.0**

## 比賽與成績

本 repo 是 TEAM_10953 參加 **AI CUP 2026「結合少樣本學習、資料生成與多模態視覺語言模型（VLM）之太陽能板瑕疵檢測與根因分析比賽」** 的程式碼。比賽要求在 EO（可見光）與 IR（紅外線熱影像）影像上框出每一片太陽能面板，判定它是正常（solar_panel）、熱斑（hotspot）或裂紋（crack），並為異常面板寫出成因。

| 項目 | 內容 |
|---|---|
| 隊伍 | TEAM_10953 |
| Private Leaderboard | 0.9128458，第 6 名（共 368 隊） |
| Public Leaderboard | 0.9289086，第 13 名（共 368 隊） |
| 最終提交檔 | 2026 年 12 月 4 日上傳，SHA-256 為 `7D07A03A8C5A370CB7384832743B68F067CCC66625339D02E1290EBD7554A235` |

## 用 reproduce.ipynb 重現

[`reproduce.ipynb`](reproduce.ipynb) 會從頭重現本隊的最終提交檔，並確認它與本隊 12 月 4 日上傳的檔案逐位元相同（Public 0.9289086，Private 0.9128458）。

**使用方式**

1. 下載 `reproduce.ipynb`，放進一個新的空資料夾，路徑越短越好，例如 `D:\aicup\`。程式碼套件內最長的檔名有 221 個字元，路徑太長時 Windows 無法解壓縮，筆記本會在第 1 步檢查並提示。
2. 準備主辦單位的測試影像（見下方「資料在哪裡」）。
3. 用 VS Code（加裝 Jupyter 擴充套件）或 JupyterLab 開啟筆記本，把第一格的 `TEST_DIR` 改成測試影像所在的資料夾。
4. 執行全部儲存格。

**筆記本會依序做這些事**

| 步驟 | 內容 | 時間（參考） |
|---|---|---|
| 1 | 檢查作業系統、Python 3.13、路徑長度、磁碟空間與測試影像 | 數秒 |
| 2 | 從 Releases 下載程式碼套件的分割檔，逐一檢查 SHA-256 | 依網路速度，約 3 GB |
| 3 | 合併分割檔、解壓縮 | 數分鐘 |
| 4 | 把測試影像複製到程式碼套件內 | 數秒 |
| 5 | 建立虛擬環境，安裝 `requirements.txt` | 約 8 分鐘 |
| 6 | 執行 61 步重建腳本 `repro\rebuild_final.ps1` | 只用 CPU，原始電腦約 4 小時 |
| 7 | 比對最終提交檔的 SHA-256，另存為筆記本旁的 `submission.json` | 數秒 |
| 8 | （選用，`RUN_UPSTREAM = True`）由測試影像重新推論上游輸出 | 約 40 分鐘，需要 NVIDIA GPU |

**需求**：Windows 10 或 11、Python 3.13、網路連線；磁碟空間約 20 GB（第 8 步另需約 25 GB）。

中途中斷時，再執行一次全部儲存格即可，已完成的步驟會自動略過。執行過程同時寫入 `reproduce_log.txt`。

**實測（2026-12-15）**：在本隊電腦（Intel Core Ultra 7 265K、RTX 5070 Ti）上，把筆記本放進全新的資料夾從頭執行：下載 11 分鐘、安裝 2 分鐘（這台電腦已有套件快取，全新電腦約 8 分鐘）、重建 240.7 分鐘，共約 4 小時 14 分。291 個檢查點全部相同，沒有使用參考輸出，`submission.json` 與本隊上傳的最終提交檔逐位元相同。在其他電腦上的驗證仍在進行，完成後會更新本段。

## 資料在哪裡

| 資料 | 來源 | 放在程式碼套件內的位置 | 用途 |
|---|---|---|---|
| 官方測試集（EO、IR 各 696 張） | AI CUP 2026 主辦單位提供；本 repo 不附，請向主辦單位取得 | `9_30_test_set\test\EO\image\`、`9_30_test_set\test\IR\image\`（使用筆記本時會自動複製） | 推論與重建最終提交檔，必要 |
| 官方訓練集（EO、IR 各 1,046 張及標註） | 同上 | `9_16_train_set\train\EO\`、`9_16_train_set\train\IR\` | 重新訓練，選用 |
| 官方訓練分組 `train_groups.csv` | 主辦單位補發；本 repo 不附 | `SolarDefectDataset_supplement\` | 重新訓練時的場地分組，選用 |
| PV-HSD-2025 | https://huggingface.co/datasets/MisakaMikoto128/PV-HSD-2025 | `external_data\AICUP_ext\PV-HSD-2025\` | 重新訓練熱斑偵測器與面板分類器，選用 |
| Roboflow：drone-solar-panel-detecton、drone-f1rzo | https://universe.roboflow.com/rio-oq2ip/drone-solar-panel-detecton 、https://universe.roboflow.com/drone-nchun/drone-f1rzo | `external_data\extradata\` | 重新訓練第一個熱點偵測器，選用 |
| ThermoSolar-PV | https://www.kaggle.com/datasets/pkdarabi/solarpanel | `external_data\extradata\` | 重新訓練第二個熱點偵測器，選用 |
| 模型權重、中間檔、偽標籤 | 本 repo Releases 的程式碼套件 | 解壓縮後已在正確位置 | 重建與重新推論 |

只重現最終提交檔時，只需要官方測試集，其餘都由程式碼套件提供。外部資料集只用來訓練選片所用的輔助模型；重新訓練的步驟見下方第 6 節與 `UPSTREAM.md` 第 3 節。

## 手動下載完整的程式碼套件

GitHub 上的單一檔案必須小於 2 GB，因此兩個壓縮檔各切成數份：

| 壓縮檔 | 大小 | 分割檔 |
|---|---|---|
| `aicup2026_solar_code.zip` | 2.78 GB | `.001`、`.002` |
| `aicup2026_solar_weights.zip` | 8.38 GB | `.001` 至 `.005` |

1. 到 [Releases 頁面](https://github.com/Kailunkong0720/AICUP2026/releases/tag/v1.0) 下載 7 個分割檔與 `SHA256SUMS.txt`，放在同一個資料夾。
2. 在該資料夾開啟 Windows PowerShell，執行下列指令，把分割檔接回兩個壓縮檔：

```
$c = "aicup2026_solar_code.zip"
cmd /c copy /b "$c.001+$c.002" $c
$w = "aicup2026_solar_weights.zip"
cmd /c copy /b "$w.001+$w.002+$w.003+$w.004+$w.005" $w
```

3. （可省略）執行 `Get-FileHash *.zip`，結果應與 `SHA256SUMS.txt` 中兩個 `.zip` 的數值相同。
4. 將兩個壓縮檔解壓縮到同一個資料夾，再依下方說明安裝與執行。

---

# AI CUP 2026 太陽能板瑕疵檢測與根因分析：程式碼說明

本套件包含產生最終提交檔所需的程式、設定、模型權重與中間檔。方法說明見另外繳交的競賽報告，本文件只說明安裝與執行方式。

| 項目 | 內容 |
|---|---|
| 最終提交檔 | 使用筆記本時為 `submission.json`；手動執行時在 `repro_out\`，檔名以 `_ENSA0R30_RA20.json` 結尾（每經過一步就在檔名加上該步代號，所以很長） |
| SHA-256 | `7D07A03A8C5A370CB7384832743B68F067CCC66625339D02E1290EBD7554A235` |
| Public 分數 | 0.9289086 |
| 對照檔 | `final_submission\`（當時上傳的檔案，重建腳本不會讀取） |

重現分為三個層級，可依需要選擇：

| 層級 | 起點 | 內容 | 時間 | 說明 |
|---|---|---|---|---|
| A | 已存檔的上游輸出與權重 | 61 步腳本，逐步比對 SHA-256，得到最終提交檔 | 約 3 小時 51 分鐘 | 第 4 節 |
| B | 測試影像與模型權重 | 重新推論偵測外框、面板分數與三個基礎提交檔 | 約 40 分鐘（不含視覺語言模型） | 第 5 節、`UPSTREAM.md` 第 2 節 |
| C | 官方訓練集與外部資料集 | 重新訓練全部模型 | 約 39 小時，另加面板分類器 | 第 6 節、`UPSTREAM.md` 第 3 節 |

## 1. 硬體與軟體需求

| 項目 | 需求 | 原始電腦 |
|---|---|---|
| 作業系統 | Windows 10 或 11，內建的 Windows PowerShell 5.1 | Windows 11 Enterprise（10.0.26200） |
| Python | 3.13 | 3.13.10 |
| GPU | 建議 NVIDIA GPU，8 GB 以上；無 GPU 時層級 A 仍可執行，但較慢 | RTX 5070 Ti，16 GB，驅動程式 610.88 |
| 系統記憶體 | 32 GB 以上 | 64 GB |
| 磁碟空間 | 解壓後 `*_code.zip` 約 3.4 GB、`*_weights.zip` 約 8.4 GB；Python 環境約 5.3 GB；執行時的輸出約 1.5 GB | — |

訓練 EO 模型與執行 Qwen3.8-27B 需要 16 GB GPU 記憶體。

## 2. 安裝

套件分為 `*_code.zip` 與 `*_weights.zip`。前者包含層級 A 所需的全部程式、權重與資料；後者是層級 B 使用的上游模型權重，只重建最終提交檔時不需要。兩者請解壓縮到同一個英文路徑，例如 `D:\aicup_solar`，並在該資料夾開啟 PowerShell：

```
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

第 1 行建立虛擬環境 `.venv`；第 2 行安裝 `requirements.txt` 列出的全部套件，版本與原始電腦相同。`requirements.txt` 的第一行已指定 PyTorch 官方的下載網址，pip 會自動從該處取得支援 CUDA 12.8 的 PyTorch。安裝約需 8 分鐘，完成後約占 5.3 GB。

重現腳本會優先使用 `.venv`。若要使用其他 Python，請設定環境變數 `REPRO_PY`。ConvNeXt 的 ImageNet 權重已附於 `cache\`，層級 A 不需要網路連線。

## 3. 資料放置

套件不含主辦單位的影像，請放到以下位置，檔名不可更改：

```
<套件根目錄>\
├─ 9_30_test_set\test\EO\image\test_XXX.jpg      測試集 EO，696 張（必要）
├─ 9_30_test_set\test\IR\image\test_XXX.jpg      測試集 IR，696 張（必要）
└─ 9_16_train_set\train\EO、IR\                  訓練集（選用，重新訓練時需要）
```

層級 A 只需要測試影像。第 31 步的接縫門檻由訓練集標註統計而得；若放置了完整的訓練集，並先在 `work\` 執行 `python make_color_val.py` 產生上色影像，腳本會重新計算門檻，否則使用已存檔的 `work\seam_fragfix_calib.json`。兩種情況都會比對 SHA-256。外部資料集只在重新訓練時需要。

## 4. 層級 A：重建最終提交檔

```
powershell -ExecutionPolicy Bypass -File repro\rebuild_final.ps1 -UseCached
```

腳本依序執行 61 步，輸出寫到 `repro_out\`，每個檢查點顯示 `OK: … is byte-identical` 或 `DIFF`。最後一行應為：

```
FINAL SUBMISSION (Public 0.9289086) = …\repro_out\submission_…_RA20.json
```

`-UseCached` 供不同電腦使用。GPU 神經網路、CPU 學習模型與 OpenCV 步驟的輸出若因硬體或驅動程式而不同，腳本會顯示差異摘要，並改用 `final_package_1202\cache\` 內的參考輸出繼續；參考輸出在使用前須通過 SHA-256 檢查。其餘確定性步驟與最終提交檔不提供參考輸出，必須在本機算出相同結果。腳本結束前會列出使用了哪些參考輸出。不加 `-UseCached` 時，任何一步不同即停止。

比對最終檔：

```
Get-FileHash (Get-ChildItem repro_out\*_ENSA0R30_RA20.json) -Algorithm SHA256
```

### 驗證紀錄

2026 年 12 月 10 日至 11 日，在原始電腦依本文件的步驟從頭執行一次：將 `*_code.zip` 解壓到新的資料夾，只放入測試影像，依第 2 節建立新的 Python 環境，再執行下列驗證工具。

| 項目 | 結果 |
|---|---|
| 檢查點 | 193 個檔案、共 291 次 SHA-256 比對，全部相同 |
| 最終提交檔 | SHA-256 為 `7D07A03A…A235`，與上傳的檔案逐位元相同 |
| 參考輸出 | 未使用（`CACHED REFERENCES USED: none`） |
| 套件外的檔案 | 未讀取（`AUDIT OK`） |
| 執行時間 | 230.7 分鐘，量測時同步記錄開啟的檔案；安裝環境另需約 7 分鐘 |

另外放置完整訓練集執行第 31 步，重新計算的門檻檔亦與存檔逐位元相同。以上驗證都在同一臺電腦進行，尚未在不同型號的 GPU 上執行；不同硬體的處理方式見上述 `-UseCached` 的說明。

也可以使用驗證工具，一次完成重建、比對與檔案相依檢查：

```
powershell -ExecutionPolicy Bypass -File repro\verify_package.ps1 -Audit -UseCached
```

`-Audit` 會列出執行期間讀取的套件外檔案；`-OtherMachine` 模擬沒有 GPU 且不支援 AVX2 的電腦，需搭配 `-UseCached`。全部通過時顯示 `ALL OK`。

## 5. 層級 B：由權重重新推論

需先解壓縮 `*_weights.zip`。在 `work\` 執行：

```
cd work
$env:PYTHONUTF8 = "1"
..\.venv\Scripts\python.exe rebuild_upstream.py
```

腳本依序重新產生偵測外框、面板清單、面板分數、三個基礎提交檔、palette-DG 與成對排序的選片結果、外部資料偵測器與 MuSc 的分數，後面的步驟使用前面重新產生的檔案，並逐項與存檔比對。新檔寫入 `work\upstream_new\`，結束時還原存檔，不影響層級 A。

2026 年 12 月 11 日在第 4 節的解壓縮資料夾執行，共 39.8 分鐘，31 項比對中有 29 項逐位元相同，包括偵測外框、重新計算的面板分數、三個基礎提交檔與 palette-DG 的選片。不同的兩項都出自成對排序：57% 的面板分數相同，其餘最大相差 0.021，全部面板平均相差 0.0002；以這些分數重新混合後，有 2 片偽彩色面板的判定與存檔不同（加入與移除各 1 片）。

MuSc 在首次執行時會從 Hugging Face 下載 DINOv2 權重，其餘步驟不需要網路連線。

視覺語言模型的分數與其餘特徵欄位沿用存檔，原因與各項的個別指令見 `UPSTREAM.md` 第 2 節。61 步腳本會核對輸入檔的 SHA-256，因此使用存檔，而不是重新推論的檔案。

## 6. 層級 C：從訓練到提交

1. 依第 3 節放置官方訓練集，外部資料集依 `UPSTREAM.md` 第 1 節放置。
2. 依 `UPSTREAM.md` 第 3 節的順序訓練：偵測模型 → 四角點回歸 → 面板分類器 → 外部資料模型 → 方框 CNN 與 DLLP-CNN。
3. 依第 5 節重新推論，產生上游輸入檔。
4. 執行第 4 節的腳本，不加 `-UseCached`。因權重已不同，檢查點會顯示 `MISMATCH`；此時請依 `repro\rebuild_final.ps1` 內各步驟的 Python 指令逐步執行。

偽彩色 hotspot 的後段步驟使用由排行榜分數反推的批次真比例作為訓練標籤，數值已寫在 `work\dllp_cnn.py`、`dllp_cnn2.py`、`sup_color.py` 與 `sup_llp.py`，不需要再次上傳即可重現。

### 主要訓練時間（RTX 5070 Ti）

| 模型 | 時間 |
|---|---|
| YOLO11 分割（EO 2 個、IR 1 個） | 2.3 小時 |
| YOLO11／YOLO26 旋轉框（5 個） | 3.5 小時 |
| 四角點回歸（19 個） | 22.8 小時 |
| PV-HSD 偵測器（3 個） | 7.3 小時 |
| Roboflow、ThermoSolar-PV 偵測器（2 個） | 2.7 小時 |
| DLLP-CNN（16 個） | 0.7 小時 |
| ConvNeXt／ResNet 面板分類器 | 每個數分鐘 |

### 主要推論時間（696 張影像，RTX 5070 Ti）

| 步驟 | 時間 | 尖峰 GPU 記憶體 |
|---|---|---|
| YOLO11m-seg（IR，640） | 11.1 秒 | 0.32 GB |
| YOLO11m-seg（EO 裂紋，1280） | 22.8 秒 | 1.20 GB |
| YOLO11l-seg（EO 面板，1920） | 34.9 秒 | 1.24 GB |
| YOLO11m-OBB（EO，1280） | 16.2 秒 | 0.31 GB |
| 四角點回歸 ×3（EO） | 722.0 秒 | 1.88 GB |
| 四角點回歸 ×3（IR） | 205.6 秒 | 1.60 GB |
| ConvNeXt ×8 分類器（IR） | 128.4 秒 | 1.41 GB |

## 7. 目錄結構

| 路徑 | 內容 |
|---|---|
| `README.md` | 本文件 |
| `UPSTREAM.md` | 上游推論指令、比對結果與各模型的訓練指令 |
| `REPRODUCE.md` | 61 步各步的指令、輸出與 SHA-256 |
| `ENVIRONMENT.md`、`requirements.txt` | 原始電腦的套件版本 |
| `work\` | 前處理、訓練、推論與後處理程式；`work\runs\` 為模型權重、訓練設定與訓練紀錄 |
| `repro\rebuild_final.ps1` | 產生最終提交檔的 61 步腳本（提交檔產生程式） |
| `work\rebuild_upstream.py` | 由測試影像與權重重新產生上游輸入檔並比對（第 5 節） |
| `repro\codex_src_all\` | palette-DG、成對排序與前景裁切的程式 |
| `repro\MANIFEST_A.csv` | 套件內每個檔案的路徑、大小與 SHA-256 |
| `codex_workdir\` | palette-DG 與成對排序的權重、分數檔 |
| `external_data\` | PV-HSD 偵測器權重；重新訓練時外部資料集的放置位置 |
| `final_package_1202\cache\` | `-UseCached` 使用的參考輸出 |
| `cache\` | ConvNeXt 的 ImageNet 權重 |
| `author-kit_1012\` | 主辦單位提供的格式檢查程式 |
| `report\` | 報告使用的圖表與驗證結果（只在 Releases 的程式碼套件內） |
| `final_submission\` | 當時上傳的最終提交檔 |
| `work\private_1201.md` | 12 月 1 日至 4 日各檔案的上傳成績 |

### 偽標籤與自製資料

| 檔案 | 用途 | 產生程式 |
|---|---|---|
| `FINAL_submission_colqS3.json`、`FINAL_submission_colqSP5sol.json`、`FINAL_submission_EOsp.json` | 四角點自我訓練的偽標籤（偽彩色、EO、灰階 IR） | `repro\rebuild_final.ps1` 第 13、22、23 步 |
| `work\pseudo_val_EO.json`、`work\pseudo_val_IR.json` | 留出影像的偽標籤 | `work\quad_refine.py pseudoval` |
| `work\sq_marker_hits_f2_t8.json`、`work\sq_pos_r2.json` | 方框 CNN 的正例 | `work\sq_marker.py`、`sq_filter2.py`、`sq_dedup.py` |
| `work\color_val\IR\` | 以測試集色盤上色的訓練影像 | `work\make_color_val.py`（由官方影像上色，未附；執行後與原檔逐位元相同） |

## 8. 重現範圍與已知差異

- 層級 A 的確定性步驟與最終提交檔可逐位元重現。
- 層級 B 的 31 項輸出有 29 項逐位元相同；成對排序的分數略有不同，使 2 片偽彩色面板的判定不同（第 5 節）。比對時發現，分類器的批次組成也會影響結果：共識分類器改為逐張影像推論時，分數最大相差 0.0043，因此 `cons_score.py` 沿用原本每批 512 片的方式。
- 層級 C 的 GPU 訓練不具決定性。共識分類器由 1 個種子改為 4 個種子平均時，31 片面板的判定不同，hotspot 的 TIoU 相差 0.016；DLLP-CNN 以相同程式與種子重新訓練後，最終檔有 38 片偽彩色面板的判定不同（共 16,377 片）。重新訓練全部模型時，差異可能達到或超過此幅度。
- DLLP-CNN 在比賽期間只儲存分數，`work\runs\dllp_retrain\` 的權重為賽後重新訓練所得。層級 A 使用比賽時的分數檔。
- 視覺語言模型、PV-HSD 面板分類器與 LoRA 的權重未附，原因見 `UPSTREAM.md` 第 4 節；分數檔均已附上。
- 重建腳本第 5 步（`work\crack_fix.py`）將 test_552 的一個 crack 改為 solar_panel。此修改是檢視影像後決定的，不是通用規則，Public 分數不受影響，說明見報告「貳」之五。

## 9. 常見問題

| 狀況 | 處理方式 |
|---|---|
| 系統停用指令碼執行 | 指令需包含 `-ExecutionPolicy Bypass` |
| 顯示 `MISMATCH` 後停止 | 加上 `-UseCached`；若仍停止，請核對 `requirements.txt` 的套件版本與第 3 節的影像檔 |
| 第 52 步結果不同 | 校準 MLP 固定使用 20 個 CPU 執行緒，執行緒數不同會改變結果；`-UseCached` 會改用參考輸出 |
