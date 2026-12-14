# -*- coding: utf-8 -*-
"""全自動結構修正流程（11/21；使用者要求「不可手動修改答案，換電腦跑要得到同樣結果」）。
從 FINAL_submission_IRsp3_clip.json 的上游 cf2raw 開始，依序執行每一個自動規則；程式裡不出現任何影像名稱 / 框編號。
和 11/17～11/21 的人工版差別：cf2 不還原 test_034、grid 不還原 EO 094 / 604 / 335 / 550、C 不還原 366 / 525 / 690
（都改為直接採用規則輸出）；A 用「兩半方向要和鄰居一致」、G 用「證據框要正常 + 方向一致」取代人工排除；
E / F2 / H / I / J 改成對全部影像自動執行的規則（uncovered_fill / grid_rebuild auto_extra / strip_regroup find_groups）。
中間檔放 work/auto/，最後輸出 submission_AUTO.json。
用法：python auto_chain.py            （現行最終檔 submission_AUTO.json）
      python auto_chain.py obb=1      （11/19 OBB 版：灰階近拍改用旋轉框偵測 → submission_AUTO_OBB.json；排行榜 0.8911405 不採用）
      python auto_chain.py obb=tilt   （只對陣列傾斜 > 25° 的灰階近拍圖用 OBB → submission_AUTO_OBBT.json）
      python auto_chain.py obb=tilt eo=all （再加：全部 EO 圖用 EO 旋轉框 → submission_AUTO_OBBT_EO.json；11/19 排行榜 0.8915609）
      python auto_chain.py obb=tilt eo=pick（上面兩條流程都跑，每張 EO 圖依框面積離散度選一邊 → submission_AUTO_OBBT_EOP.json）
      再加 eoh=1：EO 混合（OBB 決定面板組成、分割流程決定邊界；eo_hybrid.py）→ 檔名多 _EOH
      再加 col=1 / avg / debias / debiasavg：最後把彩色 IR 換成 OBB 框 / 和原本四角平均 / 去全域偏差 / 去偏差再平均（obb_color.py）
        → 檔名多 _COL / _COLAVG / _COLB / _COLBAVG（11/24：COL 排行榜 0.8902321 ❌，OBB 框整體偏大）
      再加 eoref=t / 0（11/25）：EO 旋轉框的四角修正改用老師模型（只用訓練集 GT）/ 不修正 → 檔名多 _RT / _R0
      再加 eorun=EO_obbL：EO 旋轉框改用 YOLO11l 版（runs/EO_obbL）→ 檔名多 _L
      再加 dense=1：灰階密集改用 1024 旋轉框（runs/IR_obb1024）→ 檔名多 _D（例 submission_AUTO_OBBT_EOP_D.json）
      dense 可用 irrun= 與 irsz= 指定其他已訓練模型，會用獨立輸出路徑與尺寸標籤。
"""
import hashlib, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
A = "work/auto/"

STEPS = [
    # (說明, 指令參數, 輸出檔)
    ("cf2：裁到影像內（不還原 test_034）", ["clip_build.py", "base=submission_TC_IRsp3_cf2raw.json", "out=" + A + "a01_cf2.json"], A + "a01_cf2.json"),
    ("gfix：亂框掃描", ["garble_scan.py", "file=" + A + "a01_cf2.json"], None),
    ("gfix：內部亂框重建", ["garble_fix.py", "base=" + A + "a01_cf2.json", "out=" + A + "a02_gfix.json"], A + "a02_gfix.json"),
    ("grid：格子複製重建（不還原）", ["grid_rebuild.py", "base=" + A + "a02_gfix.json", "out=" + A + "a03_grid.json"], A + "a03_grid.json"),
    ("格子稽核（A / C / D 用）", ["lattice_audit.py", "file=" + A + "a03_grid.json"], None),
    ("A：雙片框拆分", ["split_doubles.py", "base=" + A + "a03_grid.json", "out=" + A + "a04_A.json"], A + "a04_A.json"),
    ("B：彩色碎片", ["remove_frags.py", "base=" + A + "a04_A.json", "out=" + A + "a05_B.json", "kinds=IRcol_dense"], A + "a05_B.json"),
    ("C：半片合併", ["merge_halves.py", "base=" + A + "a05_B.json", "out=" + A + "a06_C.json"], A + "a06_C.json"),
    ("接縫拆分", ["split_seam.py", "base=" + A + "a06_C.json", "out=" + A + "a07_seam.json"], A + "a07_seam.json"),
    ("D：格子漏框", ["fill_holes.py", "base=" + A + "a07_seam.json", "out=" + A + "a08_D.json"], A + "a08_D.json"),
    ("E / I / J 第一輪：未覆蓋前景、碎片群", ["uncovered_fill.py", "base=" + A + "a08_D.json", "out=" + A + "a09_E.json"], A + "a09_E.json"),
    ("F1：框內背景掃描", ["box_anomaly_scan.py", "file=" + A + "a09_E.json"], None),
    ("F1：背景誤報", ["bg_fp_remove.py", "base=" + A + "a09_E.json", "out=" + A + "a10_F1.json"], A + "a10_F1.json"),
    ("F2：亂框 + 重疊鄰居重建", ["grid_rebuild.py", "base=" + A + "a10_F1.json", "out=" + A + "a11_F2.json", "auto_extra=1"], A + "a11_F2.json"),
    ("G：碰邊雙片框", ["split_edge_doubles.py", "base=" + A + "a11_F2.json", "out=" + A + "a12_G.json"], A + "a12_G.json"),
    ("H：上下兩條長條", ["strip_regroup.py", "base=" + A + "a12_G.json", "out=" + A + "a13_H.json"], A + "a13_H.json"),
    ("G 內部雙片框", ["split_edge_doubles.py", "base=" + A + "a13_H.json", "out=" + A + "a14_Gin.json", "inner=1"], A + "a14_Gin.json"),
    ("E / I / J 第二輪", ["uncovered_fill.py", "base=" + A + "a14_Gin.json", "out=" + A + "a15_IJ.json"], A + "a15_IJ.json"),
]


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest().upper()


def obb_steps(tilt=None, eo=False, dense=False, eorun="EO_obb", irrun="IR_obb1024", irsz=1024, eoref="sp", eosz=None):
    """11/19 OBB 版：cf2 裁切後，灰階近拍 IR 改用旋轉框偵測（obb_gray.py），後面所有結構規則照跑；
    碎片規則的容器也可以是 hotspot 框（frag_any=1）。中間檔 work/auto_obb/，輸出 submission_AUTO_OBB.json。
    eo=True（11/19 使用者要求上傳實測，排行榜 0.8915609）：再把全部 EO 圖改用 EO 旋轉框（runs/EO_obb），crack 標記依重疊轉移。
    dense=True（11/19）：灰階密集 IR 改用 1024 訓練的旋轉框（runs/IR_obb1024；密集場地留出驗證 0.9477 → 0.9578；只在 Private 計分）；
      第一版沒有保護 → 測試集遠距離密集圖整排框成一個（面板 6,359 → 5,457、test_556 84 → 5，SHA 97E235A6…，不用）→ 加 guard=0.95。
    中間檔 work/auto_obb[t][_eo][_d]/，輸出 submission_AUTO_OBB[T][_EO][_D].json。"""
    # eorun（11/19）：EO 旋轉框模型，預設 runs/EO_obb（m）；例 eorun=EO_obbL → 名稱多 _L
    sfx = "" if eorun == "EO_obb" else "_" + eorun.replace("EO_obb", "")
    # eoref（11/25）：EO 旋轉框的四角修正模型（obb_gray.py ref=；sp 預設、t 老師、0 不修正）→ 名稱多 _r<eoref>
    sfx += "" if eoref == "sp" else "_r" + eoref
    dtag = ("_d" if irrun == "IR_obb1024" and irsz == 1024 else "_d%d" % irsz) if dense else ""
    tag = ("t" if tilt is not None else "") + ("_eo" + sfx if eo else "") + dtag
    B = "work/auto_obb%s/" % tag
    final = "submission_AUTO_OBB%s.json" % tag.replace("t", "T", 1).upper().replace("_EO", "_EO").replace("_D", "_D")
    src = B + "a01b_obb.json"
    st = []
    for name, args, out in STEPS:
        args = [a.replace(A, B) for a in args]
        out = out.replace(A, B) if out else None
        if args[0] == "uncovered_fill.py":
            args = args + ["frag_any=1"]
        st.append((name, args, out))
        if out == B + "a01_cf2.json":
            extra = [] if tilt is None else ["tilt=%g" % tilt]
            st.append(("OBB：灰階近拍改用旋轉框偵測" + ("" if tilt is None else "（只做傾斜 > %g°）" % tilt),
                       ["obb_gray.py", "base=" + B + "a01_cf2.json", "out=" + src] + extra, src))
            if dense:
                st.append(("OBB：灰階密集改用 %d 旋轉框偵測" % irsz,
                           ["obb_gray.py", "base=" + src, "out=" + B + "a01bd_dense.json", "kinds=IRgray_dense", "run=" + irrun, "sz=%d" % irsz, "guard=0.95"],
                           B + "a01bd_dense.json"))
                src = B + "a01bd_dense.json"
            if eo:
                st.append(("OBB：全部 EO 改用旋轉框偵測",
                           ["obb_gray.py", "base=" + src, "out=" + B + "a01c_eoobb.json", "kinds=EO", "run=" + eorun]
                           + ([] if eoref == "sp" else ["ref=" + eoref]) + ([] if eosz is None else ["sz=%d" % eosz]), B + "a01c_eoobb.json"))
                src = B + "a01c_eoobb.json"
    # 後面的步驟從最後一個 OBB 輸出開始讀
    st = [(n, [x.replace("base=" + B + "a01_cf2.json", "base=" + src).replace("file=" + B + "a01_cf2.json", "file=" + src)
               if not a[0] == "obb_gray.py" else x for x in a], o) for n, a, o in st]
    return st, B, final


def main():
    global STEPS, A
    final = "submission_AUTO.json"
    if "obb=1" in sys.argv[1:]:
        STEPS, A, final = obb_steps()
    elif "obb=tilt" in sys.argv[1:] and "eo=pick" in sys.argv[1:]:
        # 11/19 EO 逐張選擇：兩條流程都跑完，最後每張 EO 圖依框面積離散度選一邊（eo_pick.py）
        dn = "dense=1" in sys.argv[1:]
        er = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("eorun=")), "EO_obb")
        ir = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("irrun=")), "IR_obb1024")
        irsz = int(next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("irsz=")), "1024"))
        rf = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("eoref=")), "sp")
        sfx = ("" if er == "EO_obb" else "_" + er.replace("EO_obb", "")) + ("" if rf == "sp" else "_r" + rf)
        s1, d1, _ = obb_steps(tilt=25, dense=dn, irrun=ir, irsz=irsz)
        # eosz（11/25）：EO 旋轉框推論尺寸（預設 1280；例 eorun=EO_obb1920 eosz=1920，名稱由 eorun 區分）
        es = next((int(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("eosz=")), None)
        s2, d2, _ = obb_steps(tilt=25, eo=True, dense=dn, eorun=er, irrun=ir, irsz=irsz, eoref=rf, eosz=es)
        for d in (d1, d2):
            os.makedirs(os.path.join(ROOT, d), exist_ok=True)
        dtag = ("_d" if ir == "IR_obb1024" and irsz == 1024 else "_d%d" % irsz) if dn else ""
        A = "work/auto_obbt_eop%s%s/" % (sfx, dtag)
        final = "submission_AUTO_OBBT_EOP%s%s.json" % (sfx.upper(), dtag.upper())
        STEPS = s1 + s2 + [("EO 逐張選擇（框面積離散度）", ["eo_pick.py", "base=" + s1[-1][2], "obb=" + s2[-1][2],
                                                  "out=" + A + "a16_pick.json"], A + "a16_pick.json")]
        # eoh=1（11/24）：EO 混合 —— OBB 決定面板組成、分割流程決定每片邊界（eo_hybrid.py；沒看過的 G01+G07 0.9857 → 0.9864）
        if "eoh=1" in sys.argv[1:]:
            STEPS.append(("EO 混合（OBB 組成 + 分割邊界）", ["eo_hybrid.py", "base=" + s1[-1][2], "obb=" + A + "a16_pick.json",
                                                    "out=" + A + "a16h_eoh.json"], A + "a16h_eoh.json"))
            final = final.replace(".json", "_EOH.json")
        # col=1 / col=avg（11/24）：最後再把彩色 IR 換成 OBB 框（obb_color.py；avg = 和原本的框四角平均）
        cm = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("col=")), None)
        if cm:
            # cm：1 = 換 OBB、avg = 和原本四角平均、debias = 扣掉相對原本的全域偏差、debiasavg = 去偏差後再平均
            av, db = "avg" in cm, "debias" in cm
            sfx = "COL" + ("B" if db else "") + ("AVG" if av else "")
            STEPS.append(("彩色 IR 改用旋轉框" + ("（去全域偏差）" if db else "") + ("（和原本四角平均）" if av else ""),
                          ["obb_color.py", "base=" + A + "a16_pick.json", "out=" + A + "a17_%s.json" % sfx.lower(),
                           "run=IR_obb1024", "sz=1024", "guard=0.95"] + (["avg=1"] if av else []) + (["debias=1"] if db else []),
                          A + "a17_%s.json" % sfx.lower()))
            final = final.replace(".json", "_%s.json" % sfx)
    elif "obb=tilt" in sys.argv[1:]:
        er = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("eorun=")), "EO_obb")
        ir = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("irrun=")), "IR_obb1024")
        irsz = int(next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("irsz=")), "1024"))
        STEPS, A, final = obb_steps(tilt=25, eo="eo=all" in sys.argv[1:], dense="dense=1" in sys.argv[1:], eorun=er, irrun=ir, irsz=irsz)
    os.makedirs(os.path.join(ROOT, A), exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    t0 = time.time()
    start = int(next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("from=")), 1))
    for i, (name, args, out) in enumerate(STEPS, 1):
        if i < start and (out is None or os.path.exists(os.path.join(ROOT, out))):
            # from=N（11/19）：中途被中斷時從第 N 步接著跑（前面步驟的輸出必須由同一指令產生）
            # 12/10：輸出不存在時改為重跑該步（全新電腦沒有先前的中間檔；eorun=EO_obb26 的第 20、21 步與預設流程相同，結果不變）
            print("[%2d/%d] %s（沿用既有輸出）" % (i, len(STEPS), name), flush=True)
            continue
        t = time.time()
        r = subprocess.run([PY, "-u"] + args, cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        tail = [l for l in r.stdout.strip().splitlines() if "triton" not in l][-2:]
        print("[%2d/%d] %s（%.0f s）" % (i, len(STEPS), name, time.time() - t), flush=True)
        for l in tail:
            print("        " + l[:300], flush=True)
        if r.returncode != 0:
            print(r.stderr[-3000:]); sys.exit("步驟 %d 失敗" % i)
        if out:
            print("        SHA-256 %s" % sha(out), flush=True)
    shutil.copyfile(os.path.join(ROOT, STEPS[-1][2]), os.path.join(ROOT, final))
    print("完成（%.0f 分）→ %s（SHA-256 %s）" % ((time.time() - t0) / 60, final, sha(final)))


if __name__ == "__main__":
    main()
