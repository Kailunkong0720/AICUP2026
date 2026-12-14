# -*- coding: utf-8 -*-
"""今晚自動化的最後一步：讀驗證結果 → 選最佳灰階設定 →（需要時）訓練全資料版 → 產生候選檔 → 寫 night_report.md。

1. 灰階：gray_val.evaluate() 比較基準（R18、BIG4、c22）與所有 sweep 設定（3 個場景 × 2 seed 平均 F1）。
   最佳 sweep 設定若比 c22 基準好 0.01 以上，就用同設定訓練 2 個 seed 的全資料模型，測試集欄位 hot_gbest。
   也比較「全域門檻 / 每張圖 ≤1 / ≤2」哪個規則最好。
2. 彩色：若 Qwen3.8-27B 分數（q38_avg 或 q38）存在，算一致度與亮點比例，做 3 種候選。
3. 候選檔都用 build_variant.py（和主版本 0.8675 只差一件事），最後寫 night_report.md（中文）。
用法：python night_auto.py
"""
import json, os, subprocess, sys, datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
SWEEPS = {   # tag: (說明, 訓練參數, 環境變數)
    "sw_lr1": ("ConvNeXt-22k, lr 1e-4", "arch=timm:convnext_tiny.fb_in22k_ft_in1k lr=1e-4", {}),
    "sw_wd5": ("ConvNeXt-22k, weight decay 0.05", "arch=timm:convnext_tiny.fb_in22k_ft_in1k lr=3e-4 wd=0.05", {}),
    "sw_m30": ("ConvNeXt-22k, 切圖外擴 30%（含鄰居）", "arch=timm:convnext_tiny.fb_in22k_ft_in1k lr=3e-4 margin=0.3", {}),
    "sw_hr": ("ConvNeXt-22k, 切圖 96×144", "arch=timm:convnext_tiny.fb_in22k_ft_in1k lr=3e-4 crop=96x144", {}),
    "sw_os16": ("ConvNeXt-22k, 過採樣 16 倍", "arch=timm:convnext_tiny.fb_in22k_ft_in1k lr=3e-4",
                {"HOTSPOT_OVERSAMPLE": "16"}),
    "sw_os4": ("ConvNeXt-22k, 過採樣 4 倍", "arch=timm:convnext_tiny.fb_in22k_ft_in1k lr=3e-4",
               {"HOTSPOT_OVERSAMPLE": "4"}),
    "sw_aug": ("ConvNeXt-22k, 增強 blur+shift", "arch=timm:convnext_tiny.fb_in22k_ft_in1k lr=3e-4",
               {"HOTSPOT_AUG": "blur,shift"}),
    "sw_csm30": ("ConvNeXt-Small, 切圖外擴 30%", "arch=convnext_small lr=3e-4 margin=0.3", {}),
    # 追加實驗（run_night_extra*.ps1）
    "sw_cslr1": ("ConvNeXt-Small, lr 1e-4", "arch=convnext_small lr=1e-4", {}),
    "sw_lr1e6": ("ConvNeXt-22k, lr 1e-4, 6 輪", "arch=timm:convnext_tiny.fb_in22k_ft_in1k lr=1e-4 epochs=6", {}),
    "sw_lr1aug": ("ConvNeXt-22k, lr 1e-4 + 增強 blur+shift", "arch=timm:convnext_tiny.fb_in22k_ft_in1k lr=1e-4",
                  {"HOTSPOT_AUG": "blur,shift"}),
    "sw_csaug": ("ConvNeXt-Small, lr 3e-4 + 增強 blur+shift", "arch=convnext_small lr=3e-4", {"HOTSPOT_AUG": "blur,shift"}),
}
# 已經有全資料版的基本模型（組合時直接用）
EXISTING = {"cs": ["all_cnxs_lr3_s0", "all_cnxs_lr3_s1"], "c22": ["all_cnx22k_lr3_s0", "all_cnx22k_lr3_s1"]}
# 要評估的組合（排行榜之前：增強 + Small 全域 0.777、增強 + lr1e-4 每圖≤1 0.814）
MIXES = [["sw_aug", "sw_lr1"], ["sw_aug", "cs"], ["sw_aug", "sw_lr1", "cs"], ["sw_lr1", "cs"],
         ["sw_lr1aug", "cs"], ["sw_lr1aug", "sw_csaug"], ["sw_aug", "sw_csaug"], ["sw_lr1aug", "sw_aug"],
         # 03:25 加入：Small lr 1e-4 單獨全域 0.789；增強 + Small lr1e-4 全域 0.796（目前最高）
         ["sw_aug", "sw_cslr1"], ["sw_aug", "sw_lr1", "sw_cslr1"], ["sw_lr1", "sw_cslr1"],
         ["sw_lr1aug", "sw_cslr1"], ["sw_lr1aug", "sw_csaug", "sw_cslr1"]]
REPORT = []


def say(s=""):
    print(s, flush=True)
    REPORT.append(s)


def run(args, env=None):
    e = dict(os.environ, PYTHONUTF8="1", **(env or {}))
    r = subprocess.run([PY] + args, cwd=HERE, env=e, capture_output=True, text=True, encoding="utf-8")
    out = (r.stdout + r.stderr).strip().splitlines()
    return r.returncode, out


def gray_part():
    import gray_val as G
    rows = []
    base = {"R18（舊灰階分類器）": ["r18"], "BIG4（目前灰階：22k×2+Small×2）": ["c22_s0", "c22_s1", "cs_s0", "cs_s1"],
            "c22（22k×2，sweep 基準）": ["c22_s0", "c22_s1"]}
    for name, tags in base.items():
        res, m = G.evaluate(tags, verbose=False, label=name)
        if m:
            rows.append((name, None, res, m))
    for tag, (desc, _, _) in SWEEPS.items():
        res, m = G.evaluate([tag + "_s0", tag + "_s1"], verbose=False, label=tag)
        if m:
            rows.append((desc, [tag], res, m))
    for mix in MIXES:
        tags = [t + "_s%d" % s for t in mix for s in (0, 1)]
        res, m = G.evaluate(tags, verbose=False, label="+".join(mix))
        if m:
            desc = " ＋ ".join(SWEEPS[t][0] if t in SWEEPS else {"cs": "ConvNeXt-Small（目前）", "c22": "ConvNeXt-22k（目前）"}[t]
                              for t in mix)
            rows.append(("組合：" + desc, mix, res, m))
    say("## 一、灰階 hotspot 多場景驗證（GT 面板，各場景最佳 F1；fold 0 = G02 遠拍、1 = G04 近拍、2 = G01/G03）")
    say("")
    say("| 設定 | G02 | G04 | G01/G03 | **平均** | 每圖≤1 平均 | 每圖≤2 平均 |")
    say("|---|---|---|---|---|---|---|")
    for name, tag, res, m in rows:
        f = lambda k: "%.3f" % res[k]["f1"] if k in res else "—"
        say("| %s | %s | %s | %s | **%.3f** | %.3f | %.3f |" % (name, f("0"), f("1"), f("2"), m[0], m[1], m[2]))
    say("")
    base_m = next((m for n, t, r, m in rows if n.startswith("c22")), None)
    sweeps = [(n, t, r, m) for n, t, r, m in rows if t]
    best = max(sweeps, key=lambda x: max(x[3])) if sweeps else None
    big4 = next((m for n, t, r, m in rows if n.startswith("BIG4")), None)
    rule = None
    if big4:
        rule = int(np.argmax(big4))
        say("灰階選擇規則（BIG4）：全域 %.3f、每圖≤1 %.3f、每圖≤2 %.3f → 最佳：%s"
            % (big4[0], big4[1], big4[2], ["全域門檻", "每張圖最多 1 個", "每張圖最多 2 個"][rule]))
    big4_m = big4 or [0, 0, 0]

    def train_field(entry, field):
        """訓練 entry 組合需要的全資料模型（已有的直接用），平均後寫入測試集欄位 field。"""
        names = []
        for comp in entry[1]:
            if comp in EXISTING:
                names += EXISTING[comp]
                continue
            _, args, env = SWEEPS[comp]
            for s in (0, 1):
                nm = "all_%s_s%d" % (comp, s)
                if not os.path.exists(os.path.join(HERE, "runs", "hotspot_cls_%s.pt" % nm)):
                    run(["hotspot_cls.py", "train", "fold=all", "seed=%d" % s, "name=" + nm] + args.split(), env)
                if os.path.exists(os.path.join(HERE, "runs", "hotspot_cls_%s.pt" % nm)):
                    names.append(nm)
        if not names:
            return False
        code, out = run(["fold_ens.py", ",".join(names), "field=" + field])
        say("全資料模型：%s → 測試集欄位 %s" % (", ".join(names), field))
        return code == 0

    # 兩種最佳：全域排序最佳（配主版本選法，較安全）、每圖上限最佳（配每圖≤1/2）
    gbest = None
    if sweeps:
        bg = max(sweeps, key=lambda x: x[3][0])
        bc = max(sweeps, key=lambda x: max(x[3][1], x[3][2]))
        say("全域最佳：%s（%.3f；BIG4 %.3f）" % (bg[0], bg[3][0], big4_m[0]))
        say("每圖上限最佳：%s（≤1 %.3f、≤2 %.3f；BIG4 %.3f / %.3f）" % (bc[0], bc[3][1], bc[3][2], big4_m[1], big4_m[2]))
        ok_g = bg[3][0] > big4_m[0] + 0.01 and train_field(bg, "hot_gbest")
        cap = 1 if bc[3][1] >= bc[3][2] else 2
        ok_c = max(bc[3][1], bc[3][2]) > max(big4_m) + 0.01 and train_field(bc, "hot_gbestcap")
        gbest = dict(g=bg[0] if ok_g else None, c=bc[0] if ok_c else None, cap=cap)
    say("")
    return rule, gbest


def q38_part():
    d = json.load(open(os.path.join(HERE, "preds_test_tta.json"), encoding="utf-8"))
    items = [o for v in d.values() for o in v if o.get("color")]
    field = next((f for f in ("q38_avg", "q38") if all(f in o for o in items)), None)
    say("## 二、Qwen3.8-27B（彩色）")
    say("")
    if not field:
        say("Qwen3.8 分數尚未完成（請看 vlm_q38.log / vlm_probe_q38.log）。")
        return None
    code, out = run(["field_agree.py", "hot_cc,an_knn,vlm_avg,vlm8_avg,vlmI_avg3," + field])
    say("和其他判斷者的前 1100 名重疊數（右上）/ Spearman（左下）：")
    say("```")
    for line in out[-8:]:
        say(line)
    say("```")
    code, out = run(["hot_physics.py", "judges", "vlm_avg,vlm8_avg,vlmI_avg3," + field])
    say("亮點比例（好用的 VLM 52–56%；扣分的 VLM 44–49%）：")
    say("```")
    for line in out[-5:]:
        say(line)
    say("```")
    say("")
    return field


def build(name, desc, **kw):
    args = ["build_variant.py", name] + ["%s=%s" % kv for kv in kw.items()]
    code, out = run(args)
    line = next((l for l in reversed(out) if l.startswith("->")), "失敗：" + " ".join(out[-3:]))
    say("| `submission_TC_%s_eoL.json` | %s | %s |" % (name, desc, line.replace("->", "").strip()))


def main():
    say("# 今晚自動實驗報告（%s）" % datetime.datetime.now().strftime("%m/%d %H:%M"))
    say("")
    say("目前主版本：`submission_TC_consknn_g20r_eoL.json` = 0.8675（11/103）。以下候選都只和它差一件事。")
    say("")
    rule, gbest = gray_part()
    field = q38_part()
    say("## 三、自動產生的候選檔")
    say("")
    say("| 檔案 | 改了什麼 | 結果 |")
    say("|---|---|---|")
    # gcap2（BIG4 每圖≤2）和主版本完全相同 → 不再做
    if gbest and gbest["g"]:
        build("gbest_g20r", "灰階分類器改用全域最佳組合（%s），選法同主版本" % gbest["g"], gfield="hot_gbest")
    if gbest and gbest["c"]:
        build("gbest_cap%d" % gbest["cap"], "灰階分類器改用每圖上限最佳組合（%s），每張圖最多 %d 個" % (gbest["c"], gbest["cap"]),
              gray="policy", gfield="hot_gbestcap", gn="122", cap=str(gbest["cap"]))
    if field:
        c = "hot_cc,an_knn,vlm_avg,vlm8_avg,vlmI_avg3,%s" % field
        build("q38heavy", "彩色 Qwen3.8（兩輪平均）權重 = 另外 3 個 VLM 加總", color=c, w="1.5,1.5,0.5,0.5,0.5,1.5")
        build("q38rep4b", "彩色用 Qwen3.8（兩輪平均）取代 Qwen3-VL-4B", color="hot_cc,an_knn,%s,vlm8_avg,vlmI_avg3" % field,
              w="1.5,1.5,1,1,1")
        build("q38only", "彩色 VLM 只用 Qwen3.8（兩輪平均）", color="hot_cc,an_knn,%s" % field, w="1.5,1.5,3")
        build("q38add", "彩色加入 Qwen3.8 當第 4 個 VLM（4 個 VLM 各 1/8）", color=c, w="1.5,1.5,1,1,1,1")
    say("")
    say("## 四、建議上傳順序（自動判斷，起床後 Claude 會再確認）")
    say("")
    order = []
    if field:
        order.append("`submission_TC_q38heavy_eoL.json`（Qwen3.8 加重；第一輪物理檢查：換進 68% 亮點、換出 16%）")
        order.append("`submission_TC_q38rep4b_eoL.json`（Qwen3.8 取代 4B）")
    if gbest and gbest["g"]:
        order.append("`submission_TC_gbest_g20r_eoL.json`（灰階分類器全域最佳組合，選法同主版本；看 F1_TEXT 不變）")
    if gbest and gbest["c"]:
        order.append("`submission_TC_gbest_cap%d_eoL.json`（灰階每圖上限最佳組合 + 每圖≤%d；看 F1_TEXT 不變）"
                     % (gbest["cap"], gbest["cap"]))
    if field:
        order.append("`submission_TC_q38only_eoL.json`（只用 Qwen3.8，變化最大）")
    order += ["`submission_TC_gsmall_eoL.json`（灰階只用 ConvNeXt-Small，差 4 個）"]
    seen = []
    for o in order:
        k = o.split("`")[1]
        if k not in seen and os.path.exists(os.path.join(ROOT, k)):
            seen.append(k)
            say("%d. %s" % (len(seen), o))
    open(os.path.join(ROOT, "night_report.md"), "w", encoding="utf-8").write("\n".join(REPORT) + "\n")
    print("wrote night_report.md")


if __name__ == "__main__":
    main()
