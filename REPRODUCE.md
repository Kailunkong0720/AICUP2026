# 61 步對照表

本表由 `repro\make_steps.py` 依 `repro\rebuild_final.ps1` 產生。各步驟的完整參數見腳本；「輸出」為該步最後一個檢查點，SHA-256 只列前 16 碼，完整數值在腳本的 `Check` 指令中。「Public」為該步輸出當時的上傳成績，「—」表示未單獨上傳，「相同」表示上傳後分數不變。

檔名中的 `{F}` 代表 `submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65_R2`，`{M}` 代表 `{F}_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10_HD2130RM4_CALBOT10_M40_MP40_MSMALL_MH110`。

| 步驟 | 內容 | 程式（`work\`） | 裝置 | 輸出 | SHA-256 | Public |
|---|---|---|---|---|---|---|
| 1 | 以成對排序版本為基礎，將外框裁切到前景範圍並留邊；8 張灰階密集影像改用灰階模型的標籤 | `fg_build.py` | CPU | `submission_TC_fg_eo0.5_irc0.5_ird1_col0.5t_gadq.json` | `3DB9CC9B09EAB41A` | 0.8798597 |
| 2 | 計算灰階 hotspot 的電池串亮帶特徵，判斷旁路二極體成因 | `strip_feat.py`、`text_strip.py` | CPU | `submission_TC_fg_strip.json` | `501123C72D0C5779` | 0.8821735 |
| 3 | 被影像邊緣截斷的灰階面板依同圖方向轉正後重新評分，機率 0.5 以上者補入 | `orient_rescore.py`、`orient_add.py` | GPU | `submission_TC_fg_strip_or.json` | `1084156FBC3A5C7A` | 0.8830009 |
| 4 | 灰階密集影像的二極體成因判斷；以多視角對應統一同一面板的類別 | `text_strip.py`、`dense_track_fix.py` | CPU | `submission_TC_fg_strip_or_dense_trk.json` | `A21B6FD8BC1FEF6A` | 相同 |
| 5 | test_552 的一個 crack 改為 solar_panel（檢視影像後的單一修改，見報告「貳」之五） | `crack_fix.py` | CPU | `submission_TC_crackfix552.json` | `D29A98EEAA74E695` | 相同 |
| 6 | 灰階 IR 的面板格點修正：拆開合併框、補上漏框 | `ir_grid_fix.py` | CPU | `submission_TC_irgrid.json` | `C7CC7638B0499A66` | 0.8830058 |
| 7 | 刪除正常面板內的半圓形與楔形碎片 | `artifact_fix.py` | CPU | `submission_TC_artifix.json` | `4F35EC6F2D2A12D2` | 0.8833205 |
| 8 | 合併被切開的面板碎片，刪除孤立小碎片 | `merge_fix.py` | CPU | `submission_TC_mergefix.json` | `14179AD8D64DC139` | 0.8833884 |
| 9 | 處理互相重疊的不規則外框 | `overlap_fix.py` | CPU | `submission_TC_ovfix.json` | `C650B45B4DB51348` | 0.8833891 |
| 10 | 灰階 IR 四角點回歸（128、192 像素平均） | `quad_apply.py` | GPU | `submission_TC_quadENS_IR.json` | `6FFC5E364ABCA3F0` | — |
| 11 | EO 四角點回歸（128、192、256 像素平均） | `quad_apply.py` | GPU | `submission_TC_quadENS3.json` | `F75B4D73EB2BBF87` | 0.8863992 |
| 12 | 密集影像的格點重建，新增的外框經相同的四角點回歸 | `dense_regrid.py` | GPU | `submission_TC_regrid_all.json` | `8A2CBC5EB4E6EF7E` | 0.8864268 |
| 13 | 偽彩色 IR 四角點回歸（以上色訓練影像訓練） | `color_refine.py` | GPU | `submission_TC_colqS3.json` | `7F10B369963BD5B4` | 0.8895088 |
| 14 | 偽彩色外框高度校準 | `color_calib.py` | CPU | `submission_TC_colqS3H48.json` | `A42B19E7C18BF83C` | 0.8898780 |
| 15 | solar_panel 與 hotspot 分別校準外框 | `color_calib.py` | CPU | `submission_TC_colqP1s.json` | `3738804DA9E45FE7` | 0.8899866 |
| 16 | EO 外框的結構修正與漏框補齊 | `close_repair.py` | GPU | `submission_TC_colqP3.json` | `2AB0E16622390C7C` | 0.8901629 |
| 17 | 合併沿中線被切開的 EO 面板 | `eo_frag.py` | CPU | `submission_TC_colqP4.json` | `0994BB592FF71873` | 0.8902337 |
| 18 | 改用以偽彩色測試影像自我訓練的四角點模型 | `color_refine.py`、`color_calib.py`、`class_mix.py` | GPU | `submission_TC_colqSPa.json` | `273552D72CBDD626` | — |
| 19 | 加入 256 像素的自我訓練模型 | `color_refine.py`、`color_calib.py`、`class_mix.py` | GPU | `submission_TC_colqSP3a.json` | `2BB2DC03BD3C3580` | — |
| 20 | 左右翻轉平均 | `color_refine.py`、`color_calib.py`、`class_mix.py` | GPU | `submission_TC_colqSP3Ta.json` | `803E0CBEF7E94CB4` | — |
| 21 | 四個視角翻轉平均 | `color_refine.py`、`color_calib.py`、`class_mix.py` | GPU | `submission_TC_colqSP3T4a.json` | `7C6146F4108B6A72` | 0.8902858 |
| 22 | 五種輸入尺寸與四個視角平均（solar_panel） | `color_refine.py`、`color_calib.py`、`class_mix.py` | GPU | `submission_TC_colqSP5sol.json` | `1AA86DA49FB09DD7` | 0.8902872 |
| 23 | EO 改用自我訓練的四角點模型，並重新執行 EO 後處理 | `quad_apply.py`、`dense_regrid.py`、`close_repair.py`、`eo_frag.py`、`gray_swap.py` | GPU | `submission_TC_EOsp.json` | `65202B20117BBD43` | 0.8904568 |
| 24 | 灰階 IR 改用自我訓練的四角點模型 | `quad_apply.py`、`dense_regrid.py`、`gray_swap.py` | GPU | `submission_TC_IRsp3.json` | `E5B4CA162CC1BB8F` | — |
| 25 | 將所有外框裁切到影像範圍內 | `clip_build.py` | CPU | `submission_TC_IRsp3_clip.json` | `53A1F7F2C9B3A984` | 0.8905225 |
| 26 | 灰階近拍影像的結構修正 | `close_repair.py`、`gray_swap.py` | GPU | `submission_TC_IRsp3_cf2raw.json` | `176874B2A53701E9` | — |
| 27 | 18 個自動結構規則：重建格點、拆分、合併、補框與刪除背景誤判 | `make_test_kinds.py`、`auto_chain.py` | GPU | `submission_AUTO.json` | `B9C18C9CCF062788` | 0.8911951 |
| 28 | 加入旋轉框偵測器；EO 逐張在分割與旋轉框兩條流程中擇一 | `auto_chain.py` | GPU | `submission_AUTO_OBBT_EOP.json` | `CDA2DB2D92AF88D9` | 0.8915609 |
| 29 | 以其他旋轉框模型產生碎片修補的來源外框（不直接提交） | `auto_chain.py` | GPU | `submission_AUTO_OBBT_EOP_COLB.json` | `2077CED88758C013` | — |
| 30 | 以來源外框取代被切碎的面板 | `eo_fragfix.py` | CPU | `FINAL_submission_AUTO_OBBT_EOP_FF26LI.json` | `D92DA2A9F0600118` | — |
| 31 | 檢查相鄰外框的交界是否有邊框接縫，無接縫者合併；門檻由訓練集計算 | `seam_fragfix.py` | CPU | `submission_AUTO_OBBT_EOP_FF26LIS.json` | `6AA912914547BEDF` | — |
| 32 | 以相對溫差 ΔT 與 palette-DG 名次加入 80 片偽彩色 hotspot | `dt_feats.py`、`add_only2.py` | CPU | `FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json` | `1AC4A97AF65126B1` | 0.8932139 |
| 33 | 以 ΔT、PV-HSD 偵測器與 HSA 的名次平均再加入 80 片 | `conan_pvhsd_test_score.py`、`conan_hsa_score.py`、`conan_cx_build.py` | GPU | `FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json` | `AC3DF8D0AC94E137` | 0.8946964 |
| 34 | 清除重複外框 | `final_cleanup.py` | CPU | `submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL.json` | `323160C2E547EB25` | 0.8947086 |
| 35 | 以影像處理規則偵測偽彩色影像中的小方框標記 | `sq_marker.py`、`sq_filter1.py` | CPU | `sq_marker_hits_f.json` | `AFCCDF0D3BF6281F` | — |
| 36 | 含方框標記的面板改為 hotspot（13 片） | `sq_add_build.py` | CPU | `submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ13.json` | `49A46E6A0D456E39` | 0.8963517 |
| 37 | 放寬規則並加入後濾波（再加 32 片） | `sq_filter2.py`、`sq_add_build.py` | CPU | `submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45.json` | `CF4D1EE931E1EB46` | 0.8999249 |
| 38 | 降低邊框門檻後再偵測一次 | `sq_marker.py`、`sq_filter2.py`、`sq_add_build.py` | CPU | `submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8.json` | `43F7A6D8BD19C2D2` | — |
| 39 | 方框 CNN 第 1 輪推論與加片 | `sq_cnn.py`、`sq_cnn_add.py` | GPU | `submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ45_T8_CN65.json` | `3FC58A069105B02C` | 0.9055026 |
| 40 | 方框 CNN 第 2 輪推論與加片 | `sq_cnn.py`、`sq_cnn_add.py` | GPU | `{F}.json` | `61598BC2ADED4078` | 0.9118548 |
| 41 | PU 學習：以方框面板為正例計算每片面板的分數 | `pu_marker.py` | CPU | `pu_marker_scores.json` | `1E4EFBBF3D462189` | — |
| 42 | 依 PU 分數加入 80 片、移除 80 片 | `pu_add_build.py`、`pu_remove_build.py` | CPU | `{F}_PU80_RM80.json` | `D491A3341E1FC9F7` | 0.9190249 |
| 43 | 建立各批次的標籤檔，訓練監督式模型第 1 版並加片 | `sq_cnn.py`、`hn_add_build.py`、`conan_cx_build.py`、`pu_add_build.py`、`sup_color.py`、`sup_add_build.py` | CPU | `{F}_PU80_RM80_SUPADD20.json` | `955704CC09B169FE` | 0.9203304 |
| 44 | 產生一個批次標籤檔（只作訓練標籤） | `sup_remove_build.py` | CPU | `{F}_PU80_RM80_SUPRM37.json` | `C3D808EF6DDD46F9` | — |
| 45 | 監督式模型第 2 版 | `sup_color.py`、`sup_add_build.py` | CPU | `{F}_PU80_RM80_SUPADD40.json` | `FA25DEE30605C94F` | — |
| 46 | 監督式模型第 3 版 | `sup_color.py`、`sup_add_build.py` | CPU | `{F}_PU80_RM80_SUPADD60.json` | `5E64A697A5F7BE7D` | 0.9217509 |
| 47 | 監督式模型第 4 版 | `sup_color.py`、`sup_add_build.py` | CPU | `{F}_PU80_RM80_SUPADD90.json` | `77EE4FF738AA596A` | 0.9227014 |
| 48 | 監督式模型第 5 版與其他批次標籤檔（只作訓練標籤） | `sup_color.py`、`sup_add_build.py`、`hc_remove_build.py`、`conan_cx_build.py` | CPU | `submission_AUTO_OBBT_EOP_FF26LIS_A80_CX120.json` | `CDE30A1B2F807F0D` | — |
| 49 | 以 27 個批次的真比例訓練 LLP 模型 | `sup_llp.py` | CPU | `sup_llp_scores.json` | `288150FBAD0B602A` | — |
| 50 | 移除 LLP 分數 0.30 以下的 15 片 | `llp_remove_build.py` | CPU | `{F}_PU80_RM80_SUPADD90_LLPRM15.json` | `E1E75588A19CCEA1` | 0.9229459 |
| 51 | 群組檢測：PU 第 61 至 80 名的批次中，移除基礎名次最低的 10 片 | `gt_remove_build.py` | CPU | `{F}_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10.json` | `2123A5FCDF030395` | 0.9230043 |
| 52 | 校準 MLP（5 個種子，固定 20 個執行緒），加入 20 片 | `sup_add_build.py`、`llp_remove_build.py`、`fork_batch_build.py`、`cell_grid_feats.py`、`fork2_caladd.py` | CPU | `{F}_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20.json` | `22C136B5D85E752F` | 0.9233502 |
| 53 | 移除兩張影像中重複涵蓋的外框標籤 | `fork3_overlap.py` | CPU | `{F}_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVFIX.json` | `B2C0E45F7683D276` | 相同 |
| 54 | 移除真比例低於損益平衡的 CX 第 21 至 40 名（10 片） | `cx2140_rm_build.py` | CPU | `{F}_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10.json` | `BCF895180E3771ED` | 0.9235905 |
| 55 | 移除真比例低於損益平衡的 ΔT 第 21 至 30 名（4 片） | `add_only2.py`、`hdta_seg_rm_build.py` | CPU | `{F}_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10_HD2130RM4.json` | `922081ED6BAA789D` | 0.9236647 |
| 56 | 移除校準 MLP 加片中名次較低的一半 | `cal_bot_build.py` | CPU | `{F}_PU80_RM80_SUPADD90_LLPRM15_GTPU80RM10_CALADD20_OVCXRM10_HD2130RM4_CALBOT10.json` | `CFACBCCB758B0985` | 0.9242143 |
| 57 | 各批次內依校準 MLP 移除名次較低的一半（共 39 片） | `add_only2.py`、`mlp_final_build.py` | CPU | `{M}.json` | `82A1FFAFAC1AECC9` | 0.9255316 |
| 58 | DLLP-CNN：加入前 60 名、移除後 30 名 | `cnn_build.py` | CPU | `{M}_CNNADD60_CNNRM30.json` | `0179C94E71429387` | 0.9274461 |
| 59 | 分段選片：保留有效的加入段與移除段 | `add_only2.py`、`cnn_build.py`、`cnn_seg_build.py` | CPU | `{M}_CNNADD10_CNNRM10_SEGB_R1120.json` | `447738383442D8FD` | 0.9286656 |
| 60 | 四組 DLLP-CNN 分數的共識移除 30 片 | `cnn_ens_build.py` | CPU | `{M}_CNNADD10_CNNRM10_SEGB_R1120_ENSA0R30.json` | `56527C4172C9AC82` | 0.9287899 |
| 61 | 由兩組接近損益平衡的面板中各加回 10 片，得到最終提交檔 | `cnn_ens_build.py`、`cnn_readd_build.py` | CPU | `{M}_CNNADD10_CNNRM10_SEGB_R1120_ENSA0R30_RA20.json` | `7D07A03A8C5A370C` | 0.9289086 |
