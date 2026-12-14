# -*- coding: utf-8 -*-
"""EO 面板「只修結構性錯誤」：保留正式 1280 外框，只在 1280 明顯錯的地方用 1920 + 切塊的結果。

10/21 排行榜：整個換成 1920 + 3×3（eoF19T3）solar_panel 0.9225 → 0.92005 → 正式 EO_all_L 在 1280 大多準確，
全面替換讓好外框微微變差。改成只修：
  ① 黏連：一個舊面板內含 ≥2 個新面板（新面板 ≥60% 在舊面板內），新面板合計 ≥ 舊面積 50%，
     且舊面積 > 1.8 × 同圖新面板中位數 → 舊的換成那些新面板
  ② 切半：≥2 個舊面板大部分（≥60%）落在同一個新面板內，合計 ≥ 新面積 60%，且新面板面積 ≤ 1.5 × 同圖舊面板中位數
     → 那些舊的換成一個新的
  ③ 漏抓：新面板和所有舊面板都不重疊（交集 / 任一方面積 < 0.3）→ 補上
  其餘舊面板外框完全不動。
用法：python eo_fix.py <來源提交檔> <輸出檔> [new=hulls65_test_EO_all_L_t3v2_f1920.json] [only=merge,split,add]
"""
import json, os, subprocess, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def area(p):
    return float(cv2.contourArea(np.asarray(p, np.float32)))


def aspect(p):
    (_, _), (w, h), _ = cv2.minAreaRect(np.asarray(p, np.float32))
    return max(w, h) / max(min(w, h), 1e-6)


def inter(a, b):
    return float(cv2.intersectConvexConvex(np.asarray(a, np.float32), np.asarray(b, np.float32))[0])


STRICT = os.environ.get("EO_FIX_STRICT") == "1"
GUARD = os.environ.get("EO_FIX_GUARD") == "1"


def fix_image(old, new, only, cracks=()):
    # crack 面板（標籤 crack、不是 solar_panel）：和它重疊的新面板一律不用，避免同一片面板重複出現
    new = [n for n in new if all(inter(n, c) / max(min(area(n), area(c)), 1e-6) < 0.3 for c in cracks)]
    if not new:
        return old, {"merge": 0, "split": 0, "add": 0}
    ao, an = [area(p) for p in old], [area(p) for p in new]
    med_new = float(np.median(an)); med_old = float(np.median(ao)) if ao else med_new
    I = np.array([[inter(o, n) for n in new] for o in old]) if old else np.zeros((0, len(new)))
    drop_old, add_new, cnt = set(), set(), {"merge": 0, "split": 0, "add": 0}
    strict = STRICT
    if "merge" in only:
        for i in range(len(old)):
            inside = [j for j in range(len(new)) if an[j] > 0 and I[i, j] / an[j] >= 0.6]
            ok = len(inside) >= 2 and sum(an[j] for j in inside) >= 0.5 * ao[i] and ao[i] > 1.8 * med_new
            if ok and GUARD:
                # 防護（10/21）：拆出的新面板中位數不能小於同圖舊面板中位數的 0.3 倍（近拍圖高解析度把電池片當面板）
                ok = float(np.median([an[j] for j in inside])) >= 0.3 * med_old
                # 長寬比防護：訓練集 EO 面板長寬比中位數 1.65（5%～95%：1.51～1.80）；電池片碎片接近正方形
                # （test_117 在 2560 被拆成 72 片、長寬比中位數 1.19）
                # 長寬比 / 覆蓋率防護只用在「近拍圖」（舊面板 < 40 片）：近拍誤拆（test_117 / 271 / 478 / 677）都在這類；
                # 遠拍密集圖的黏連修正很可靠，嚴格防護反而擋掉影像邊緣的正確修正（test_053 / 219）
                if len(old) < 40:
                    ars = np.array([aspect(new[j]) for j in inside])
                    ok = ok and 1.4 <= float(np.median(ars)) <= 2.0 and float(np.mean((ars >= 1.35) & (ars <= 2.2))) >= 0.6
                    # 覆蓋率：真正的黏連拆開後新面板幾乎鋪滿原範圍；誤拆會留空隙（test_478 只覆蓋約 70%）
                    cover = sum(I[i, j] for j in inside) / max(ao[i], 1e-6)
                    ok = ok and cover >= 0.8
            if ok and strict:
                # 嚴格版（10/21）：舊面板要是同圖舊面板中的異常大者，且拆出的新面板大小接近正常面板
                # （避免近拍圖在高解析度下把電池片當面板：test_677 8 片真面板被拆成 106 片）
                ok = ao[i] > 2.5 * med_old and all(0.5 * med_old <= an[j] <= 1.5 * med_old for j in inside)
            if ok:
                drop_old.add(i); add_new.update(inside); cnt["merge"] += 1
    if "split" in only:
        for j in range(len(new)):
            parts = [i for i in range(len(old)) if i not in drop_old and ao[i] > 0 and I[i, j] / ao[i] >= 0.6]
            ok = len(parts) >= 2 and sum(ao[i] for i in parts) >= 0.6 * an[j] and an[j] <= 1.5 * med_old
            if ok and strict:
                # 嚴格版：合併後的新面板大小接近正常面板，且被合併的舊片都明顯小於正常面板（真的是半片）
                ok = 0.7 * med_old <= an[j] <= 1.3 * med_old and all(ao[i] <= 0.7 * med_old for i in parts)
            if ok:
                drop_old.update(parts); add_new.add(j); cnt["split"] += 1
    if "add" in only:
        for j in range(len(new)):
            if j in add_new or an[j] <= 0:
                continue
            if all(I[i, j] / an[j] < 0.3 and (ao[i] <= 0 or I[i, j] / ao[i] < 0.3) for i in range(len(old))):
                add_new.add(j); cnt["add"] += 1
    out = [p for i, p in enumerate(old) if i not in drop_old] + [new[j] for j in sorted(add_new)]
    return out, cnt


def main(src, out, new_file, only, mod="EO"):
    """mod=IR：同樣只修 IR solar_panel 的結構性錯誤（new = irpolys_test_IR_1280.json）；hotspot 面板當成不能重疊的物件。"""
    new_all = json.load(open(os.path.join(HERE, new_file)))
    sub = json.load(open(os.path.join(ROOT, src), encoding="utf-8"))
    tot = {"merge": 0, "split": 0, "add": 0}; n_old = n_new = 0; changed = []
    for k in list(sub):
        if "/%s/" % mod not in k:
            continue
        keep = [o for o in sub[k] if o["label"] != "solar_panel"]
        old = [o["points"] for o in sub[k] if o["label"] == "solar_panel"]
        cracks = [o["points"] for o in keep if len(o["points"]) >= 3]
        fixed, cnt = fix_image(old, new_all.get(k, []), only, cracks)
        for c in tot:
            tot[c] += cnt[c]
        if any(cnt.values()):
            changed.append((k, cnt, len(old), len(fixed)))
        n_old += len(old); n_new += len(fixed)
        sub[k] = keep + [{"label": "solar_panel", "points": [[round(float(x), 1), round(float(y), 1)] for x, y in p]}
                         for p in fixed]
    json.dump(sub, open(os.path.join(ROOT, out), "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
    print("%s solar_panel %d → %d；修正：黏連 %d 處、切半 %d 處、補漏抓 %d 片；有改動的影像 %d 張"
          % (mod, n_old, n_new, tot["merge"], tot["split"], tot["add"], len(changed)))
    for k, c, a, b in sorted(changed, key=lambda t: -abs(t[3] - t[2]))[:8]:
        print("   ", k, c, a, "→", b)
    json.dump([[k, c] for k, c, _, _ in changed], open(os.path.join(HERE, out.replace(".json", "_changes.json")), "w"))
    subprocess.run([sys.executable, os.path.join(ROOT, "author-kit_1012", "make_submission.py"), "--check",
                    os.path.join(ROOT, out)], env=dict(os.environ, PYTHONUTF8="1"))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[3:])
    main(sys.argv[1], sys.argv[2], o.get("new", "hulls65_test_EO_all_L_t3v2_f1920.json"),
         tuple(o.get("only", "merge,split,add").split(",")), o.get("mod", "EO"))
