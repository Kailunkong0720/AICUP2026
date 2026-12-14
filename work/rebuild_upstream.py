# -*- coding: utf-8 -*-
r"""由測試影像與模型權重重新產生 61 步腳本的上游輸入檔，並與存檔逐項比對。
依相依順序執行：偵測外框 → 面板清單 → 面板分數 → 三個基礎提交檔 → palette-DG 與成對排序 → 外部資料偵測器 → MuSc。
每一步先移走存檔（geo_eo.py 等程式在檔案已存在時會直接讀檔，不重新推論），後面的步驟使用前面重新產生的檔案。
新檔存到 work\upstream_new\，存檔備份在 work\upstream_ref\；結束時還原存檔，因此不影響 repro\rebuild_final.ps1。
視覺語言模型與其餘特徵欄位沿用 preds_test_tta.json 內的存檔分數。
用法：python rebuild_upstream.py [keep=1]    keep=1：結束後保留重新產生的檔案，不還原
需要 *_weights.zip 的權重；MuSc 首次執行會從 Hugging Face 下載 DINOv2 權重（約 350 MB）。"""
import glob, json, os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
KEEP = "keep=1" in sys.argv[1:]
REF, NEW = os.path.join(HERE, "upstream_ref"), os.path.join(HERE, "upstream_new")
TTA = "work/preds_test_tta.json"; CR = "codex_workdir/results/"; CS = os.path.join("..", "repro", "codex_src_all")
P790 = CR + "submission_pv_palette_dg_protected790_pool1400.json"
BLEND = "submission_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json"
HULL = "work/hulls65_test_EO_all_L%s.json"
L11 = glob.glob(os.path.join(ROOT, "external_data", "AICUP_ext", "PV-HSD-2025", "runs", "fork2_pvhsd_yolo11l*", "weights", "best.pt"))
hull = lambda *a: ["geo_eo.py", "set", "submission_TC_consq_best_eoL.json", "tmp_hull.json", "run=EO_all_L", *a]
seeds = lambda t, n: ",".join(t % i for i in range(n))
# (說明, 指令, 重新產生的檔案)；欄位分數寫回 preds_test_tta.json，最後逐欄比對
STEPS = [
    ("偵測外框", ["infer.py", "test", "out=preds_test_v2b.json"], ["work/preds_test_v2b.json"]),
    ("面板清單與 hot", None, []),
    ("hot_gbest8", ["fold_ens.py", seeds("all_sw_lr1aug_s%d", 4) + "," + seeds("all_sw_cslr1_s%d", 4), "field=hot_gbest8"], []),
    ("hot_m30_4", ["fold_ens.py", seeds("all_sw_m30lr1aug_s%d", 4), "field=hot_m30_4"], []),
    ("hot_cnx", None, []),
    ("hot_consq_s0", ["cons_score.py", "all_consq_s0", "field=hot_consq_s0"], []),
    ("hot_consq_s1", ["cons_score.py", "all_consq_s1", "field=hot_consq_s1"], []),
    ("an_knn、an_resid", ["anomaly.py", "test", "cls=all_cnx"], []),
    ("hot_pdg", ["score_pdg.py"], []),
    ("hot_consq、hot_ccq", None, []),
    ("基礎提交檔 1", ["build_variant.py", "consq_best"], ["submission_TC_consq_best_eoL.json", HULL % ""]),
    ("EO 外框 3×3、1920", hull("tiles=3", "imgsz_full=1920"), [HULL % "_t3v2_f1920"]),
    ("EO 外框 3×3、2240", hull("tiles=3", "imgsz_full=2240"), [HULL % "_t3v2_f2240"]),
    ("EO 外框 1600", hull("imgsz_full=1600"), [HULL % "_f1600"]),
    ("EO 外框 2560", hull("imgsz_full=2560"), [HULL % "_f2560"]),
    ("EO 外框 2880", hull("imgsz_full=2880"), [HULL % "_f2880"]),
    ("基礎提交檔 2", ["eofixA_build.py"], ["submission_TC_consq_eoFixA.json"]),
    ("基礎提交檔 3", ["gadq_eofixA_build.py"], ["submission_TC_gadq_eoFixA.json"]),
    ("palette-DG 選片", [os.path.join(CS, "build_pv_palette_submission.py")], [CR + "submission_pv_palette_dg_candidate.json"]),
    ("保護名次", [os.path.join(CS, "build_pv_palette_protected790_submission.py")], [P790]),
    # 外擴 30% 的 palette-DG 會覆寫 preds_test_pv_palette_dg.json；成對排序讀取的是這一版分數
    ("palette-DG（外擴 30%）", [os.path.join(CS, "build_pv_palette_context_submission.py")], [CR + "preds_test_pv_palette_dg.json"]),
    ("成對排序", [os.path.join(CS, "build_pv_pairwise_bceckpt_submission.py")],
     [CR + "submission_pv_palette_pairwise_bceckpt_c005_protected790_pool1400.json", CR + "preds_test_pv_pairwise_bceckpt_c005.json"]),
    ("成對排序混合", [os.path.join(CS, "build_pv_pairwise_bceckpt_blend_candidate.py"), "0.257", "17", "1400"], [CR + BLEND]),
    ("PV-HSD YOLO11l", ["fork2_det_pipeline.py", "test", "weights=" + (L11 or ["missing"])[0], "tag=l11"], ["work/fork2_pvhsd_l11_max_scores.json"]),
    ("PV-HSD YOLO11m-P2", ["main_p2_pipeline.py", "test"], ["work/main_pvhsd_p2_max_scores.json"]),
    ("MuSc", ["fork2_musc.py", "test"], ["work/fork2_musc_top5_scores.json"]),
]
# 上述程式另外寫出的檔案：不比對，只在結束時還原
SIDE = ["work/main_pvhsd_avg_max_scores.json", "work/fork2_pvhsd_avgl11_max_scores.json", "work/fork2_musc_scores.json", "work/night_candidates.log",
        "work/preds_test_selTC_consq_best.json", "work/preds_test_selTC_gadq.json", "submission_TC_consq_eoFixA_changes.json", "work/submission_TC_consq_eoFixA_changes.json",
        CR + "pv_palette_dg_submission_build.json", CR + "pv_palette_dg_protected790_build.json", CR + "pv_palette_context_dg_submission_build.json",
        CR + "submission_pv_palette_context_dg_protected790_pool1400.json", CR + "pv_palette_pairwise_bceckpt_c005_build.json",
        CR + "pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400_build.json", CR + "preds_test_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json"]
STORED = {CR + BLEND: "repro/inputs/" + BLEND}          # 存檔在其他位置的檔案：新檔 -> 存檔
FIELDS = ["hot", "hot_gbest8", "hot_m30_4", "hot_cnx", "hot_consq_s0", "hot_consq_s1", "hot_consq", "hot_ccq", "an_knn", "an_resid", "hot_pdg", "hot_gadq"]
P = lambda r: os.path.join(ROOT, *r.split("/"))
J = lambda p: json.load(open(p, encoding="utf-8"))


def put(src, d, rel):
    q = os.path.join(d, *rel.split("/")); os.makedirs(os.path.dirname(q), exist_ok=True); shutil.copy2(src, q); return q


def nums(a, b, m):
    """兩個結構相同的 JSON 的最大絕對差；結構或文字不同時回傳 None。"""
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys(): it = [(a[k], b[k]) for k in a]
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b): it = list(zip(a, b))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)): return max(m, abs(a - b))
    else: return m if a == b else None
    for x, y in it:
        m = nums(x, y, m)
        if m is None: return None
    return m


def compare(rel, ref):
    if open(P(rel), "rb").read() == open(ref, "rb").read(): return "SAME"
    m = nums(J(P(rel)), J(ref), 0.0)
    return "DIFF（結構或選片不同）" if m is None else "DIFF（最大差 %.6f）" % m


def panels(cls, put_fields):
    """由偵測外框重新計算面板清單，並以分類器 cls 評分；其餘欄位沿用存檔。清單不同時無法沿用，停止。"""
    tmp = os.path.join(HERE, "preds_up.json"); shutil.copy2(P("work/preds_test_v2b.json"), tmp)
    run(["reclassify_hotspot.py", "preds_up.json", "fold=" + cls]); two = os.path.join(HERE, "preds_up_2stage.json")
    new, old = J(two), J(P(TTA)); os.remove(tmp); os.remove(two)
    for k in old:
        if [o["points"] for o in old[k]] != [o["points"] for o in new[k]]: raise SystemExit("面板清單與存檔不同：" + k)
        for o, n in zip(old[k], new[k]):
            if "hot" in n: o.update(put_fields(n))
    json.dump(old, open(P(TTA), "w", encoding="utf-8"), ensure_ascii=False)


def average():
    d = J(P(TTA))
    for v in d.values():
        for o in v:
            if "hot_consq_s0" in o:
                o["hot_consq"] = round((o["hot_consq_s0"] + o["hot_consq_s1"]) / 2, 5); o["hot_ccq"] = round((o["hot_cnx"] + o["hot_consq"]) / 2, 5)
    json.dump(d, open(P(TTA), "w", encoding="utf-8"), ensure_ascii=False)


def run(cmd):
    r = subprocess.run([sys.executable] + cmd, cwd=HERE, env=dict(os.environ, PYTHONUTF8="1"), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode: raise SystemExit("失敗：%s\n%s" % (" ".join(cmd), (r.stdout + r.stderr)[-1500:]))


def main():
    files = [f for s in STEPS for f in s[2]] + [TTA]
    miss = [STORED.get(f, f) for f in files if not os.path.exists(P(STORED.get(f, f)))]
    if os.path.exists(REF): raise SystemExit("work\\upstream_ref 已存在：先把其中的檔案放回原位再刪除該資料夾")
    ref = {f: put(P(STORED.get(f, f)), REF, f) for f in files if os.path.exists(P(STORED.get(f, f)))}
    had = {f: os.path.exists(P(f)) for f in files + SIDE}; [put(P(f), REF, f) for f in SIDE if had[f]]
    if miss: print("沒有存檔可比對：", miss)
    res, t0 = [], time.time()
    try:
        for name, cmd, outs in STEPS:
            t = time.time(); [os.remove(P(f)) for f in outs if os.path.exists(P(f))]
            if cmd: run(cmd)
            elif name.startswith("面板清單"): panels("all", dict)
            elif name == "hot_cnx": panels("all_cnx", lambda n: {"hot_cnx": n["hot"]})
            else: average()
            print("[%5.1f 分] %s（%.0f 秒）" % ((time.time() - t0) / 60, name, time.time() - t), flush=True)
            for f in outs:
                r = compare(f, ref[f]) if f in ref else "（無存檔）"; res.append((f, r)); print("    %s  %s" % (r, f), flush=True)
        a, b = J(P(TTA)), J(ref[TTA])
        for f in FIELDS:
            d = [abs(x[f] - y[f]) for k in b for x, y in zip(a[k], b[k]) if f in y]
            r = "SAME" if max(d) == 0 else "DIFF（最大差 %.6f）" % max(d); res.append((f, r)); print("    %s  欄位 %s（%d 片）" % (r, f, len(d)), flush=True)
        [put(P(f), NEW, f) for f in files]
        print("完成：%d 項相同、%d 項不同，共 %.1f 分鐘" % (sum(r == "SAME" for _, r in res), sum(r != "SAME" for _, r in res), (time.time() - t0) / 60))
    finally:
        if os.path.exists(P("tmp_hull.json")): os.remove(P("tmp_hull.json"))
        if not KEEP:
            for f in files + SIDE:
                q = os.path.join(REF, *f.split("/"))
                if had[f]: shutil.copy2(q, P(f))
                elif os.path.exists(P(f)): os.remove(P(f))
            shutil.rmtree(REF); print("已還原存檔；重新產生的檔案在 work\\upstream_new\\")
        elif os.path.exists(P(CR + BLEND)): shutil.copy2(P(CR + BLEND), P("repro/inputs/" + BLEND))


if __name__ == "__main__":
    main()
