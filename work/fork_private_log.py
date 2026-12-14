# -*- coding: utf-8 -*-
"""fork（12/01）：Private 分數紀錄 → 重寫 work/private_1201.md（表格 + 巢狀檔相減 + Private / Public 差異提醒）。
資料存在 work/private_1201.json（{檔名: {public: {...}, private: {...}, note}}）。
用法：
  python fork_private_log.py add name=<檔名> total=<總分> text=<F1_TEXT> tiou=<F1_TIoU> crack=<> hot=<> solar=<> [rank=<名次>] [note=<說明>]
  python fork_private_log.py show        只重寫 md
"""
import json, os, sys, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "private_1201.json")
MD = os.path.join(HERE, "private_1201.md")
# Public 子分數（提交紀錄.md；solar 未列者由總分反推：mean = (總分 − 0.3·TEXT) / 0.7）
PUBLIC = {
    "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json": dict(total=0.8946964, text=1.0, crack=0.99103, hot=0.60955, solar=0.94811, drive="59_", desc="最終檔：A80 + f3 直接選 80 片"),
    "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX60.json": dict(total=0.8941233, text=1.0, crack=0.99103, hot=0.60712, solar=None, drive="57_", desc="A80 + f3 前 60 片（CX80 的子集合）"),
    "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX100.json": dict(total=0.8938683, text=1.0, crack=0.99103, hot=0.60619, solar=None, drive="60_", desc="A80 + f3 前 100 片（含 CX80）"),
    "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX20.json": dict(total=0.8936642, text=1.0, crack=0.99103, hot=0.60508, solar=0.94816, drive="48_", desc="A80 + f3 前 20 片"),
    "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX40.json": dict(total=0.8935439, text=1.0, crack=0.99103, hot=0.60464, solar=None, drive="56_", desc="A80 + f3 前 40 片"),
    "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX120.json": dict(total=0.8930091, text=1.0, crack=0.99103, hot=0.60263, solar=None, drive="61_", desc="A80 + f3 前 120 片"),
    "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json": dict(total=0.8932259, text=1.0, crack=0.99103, hot=0.60317, solar=None, drive="43_", desc="A80（HDTA80 + 接縫 2 處；Public 為預期值）"),
    "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_V2P20.json": dict(total=None, text=None, crack=None, hot=None, solar=None, drive="63_", desc="CX80 + pvpanel v2 直接選 20 片（12/2 候選）"),
}
ALWAYS = {"FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json", "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX60.json",
          "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX100.json", "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_V2P20.json"}   # 12/1–12/2 預定上傳
NEST = [("submission_AUTO_OBBT_EOP_FF26LIS_A80_CX60.json", "FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json", "f3 第 61–80 片"),
        ("FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json", "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX100.json", "f3 第 81–100 片"),
        ("submission_AUTO_OBBT_EOP_FF26LIS_A80_CX20.json", "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX40.json", "f3 第 21–40 片"),
        ("submission_AUTO_OBBT_EOP_FF26LIS_A80_CX40.json", "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX60.json", "f3 第 41–60 片"),
        ("FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80.json", "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX20.json", "f3 第 1–20 片"),
        ("FINAL_submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80.json", "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_V2P20.json", "pvpanel v2 加 20 片"),
        ("submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL.json", "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ13.json", "白亮小方框 13 片（SQ13）"),
        ("submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ13.json", "submission_AUTO_OBBT_EOP_FF26LIS_A80_CX80_CL_SQ13_F3OUT20.json", "f3 池外 20 片（F3OUT20）")]


def fill_solar(p):
    if p.get("total") is not None and p.get("solar") is None and p.get("hot") is not None:
        p["solar"] = round(3 * (p["total"] - 0.3 * p["text"]) / 0.7 - p["crack"] - p["hot"], 5)
    return p


def f(x, n=7):
    return "—" if x is None else ("%.*f" % (n, x))


def render(db):
    L = ["# Private 分數紀錄（12/1–12/4）", "",
         "最終名次 = 截止前**最後一次**上傳的 Private 分數。本表由 `work/fork_private_log.py` 產生（資料 `work/private_1201.json`），主線轉貼成績後更新。",
         "Public 子分數取自 `提交紀錄.md`（solar 未列者由總分反推）。",
         "⚠️ 12/1 三檔確認：**Private 期網頁顯示的分數 = Public 同一套評分**（CX60 / CX100 重傳和 11/28 Public 完全相同），真正的 Private 分數不公開 → 表中「Private」欄實際是 Private 期上傳時顯示的（Public）分數；"
         "已在 Public 上傳過的檔重傳沒有新資訊，只有新檔有意義。", "",
         "## 分數表", "",
         "| 檔案（Drive） | 說明 | Public 總分 | Private 總分 | Private − Public | Private hotspot（Δ vs Public） | Private solar（Δ） | Private crack（Δ） | Private TEXT（Δ） | Private 名次 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    names = list(PUBLIC) + [n for n in db if n not in PUBLIC]
    for n in names:
        p = fill_solar(dict(PUBLIC.get(n, {})))
        q = db.get(n, {}).get("private")
        if not q and n not in db and n not in ALWAYS:
            continue
        dd = lambda a, b: "—" if a is None or b is None else "%+.5f" % (a - b)
        row = "| `%s`（%s） | %s | %s | %s | %s | %s（%s） | %s（%s） | %s（%s） | %s（%s） | %s |" % (
            n.replace("submission_AUTO_OBBT_EOP_", "…"), p.get("drive", ""), db.get(n, {}).get("note") or p.get("desc", ""),
            f(p.get("total")), f(q and q.get("total")), dd(q and q.get("total"), p.get("total")),
            f(q and q.get("hot"), 5), dd(q and q.get("hot"), p.get("hot")), f(q and q.get("solar"), 5), dd(q and q.get("solar"), p.get("solar")),
            f(q and q.get("crack"), 5), dd(q and q.get("crack"), p.get("crack")), f(q and q.get("text"), 5), dd(q and q.get("text"), p.get("text")),
            (q or {}).get("rank", "—"))
        L.append(row)
    L += ["", "## 巢狀檔相減（同一段新增片在 Public / Private 的表現）", "",
          "只加不換的巢狀檔：大檔 − 小檔 = 該段新增片的淨效果。soft-F1 下新增片的損益平衡真比例約 F/2（hotspot F ≈ 0.6 → 約 30～35%）；"
          "Δhotspot > 0 = 該段真比例高於損益平衡。Public 每 1 片真 hotspot ≈ +0.00085～0.0009（Private 的 GT 數不同，每片價值也不同，只看正負與相對大小）。", "",
          "| 段落 | Public Δhotspot | Private Δhotspot | Private Δ總分 | 判讀 |", "|---|---|---|---|---|"]
    for a, b, lab in NEST:
        pa, pb = PUBLIC.get(a, {}), PUBLIC.get(b, {})
        qa, qb = db.get(a, {}).get("private"), db.get(b, {}).get("private")
        pubd = None if pa.get("hot") is None or pb.get("hot") is None else pb["hot"] - pa["hot"]
        prd = None if not qa or not qb else qb["hot"] - qa["hot"]
        prt = None if not qa or not qb else qb["total"] - qa["total"]
        if prd is None:
            jud = "待 Private 成績"
        elif pubd is None:
            jud = "只有 Private 期成績：這段%s" % ("加分 ✓" if prd > 0 else "扣分 ❌")
        elif (prd > 0) == (pubd > 0):
            jud = "Public / Private 同方向 ✓"
        else:
            jud = "**方向相反** → Public 調出的這段在 Private 不成立"
        L.append("| %s | %s | %s | %s | %s |" % (lab, "—" if pubd is None else "%+.5f" % pubd, "—" if prd is None else "%+.5f" % prd,
                                                 "—" if prt is None else "%+.7f" % prt, jud))
    L += ["", "## 提醒（依 Private 結果自動更新）", ""]
    tips = []
    best = max(((n, v["private"]["total"]) for n, v in db.items() if v.get("private")), key=lambda x: x[1], default=None)
    if best:
        tips.append("目前 Private 最高：`%s` = %.7f → 12/4 最後一次上傳應為 Private 最高的檔（或已驗證更好的合併檔）。" % best)
    for a, b, lab in NEST:
        qa, qb = db.get(a, {}).get("private"), db.get(b, {}).get("private")
        pa, pb = PUBLIC.get(a, {}), PUBLIC.get(b, {})
        if qa and qb and pa.get("hot") is not None and pb.get("hot") is not None:
            pubd, prd = pb["hot"] - pa["hot"], qb["hot"] - qa["hot"]
            if (prd > 0) != (pubd > 0):
                tips.append("%s：Public %+.5f、Private %+.5f（方向相反）→ 片數選擇是 Public 雜訊，Private 應以實測為準。" % (lab, pubd, prd))
    if not tips:
        tips.append("尚無 Private 成績。12/1 預定順序：CX80（基準）→ CX60 → CX100；CX60 / CX80 / CX100 三檔可相減出 61–80、81–100 兩段在 Private 的真比例方向。")
    L += ["- " + t for t in tips]
    L += ["", "_更新：%s_" % datetime.datetime.now().strftime("%m/%d %H:%M")]
    open(MD, "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    db = json.load(open(DB, encoding="utf-8")) if os.path.exists(DB) else {}
    if len(sys.argv) > 1 and sys.argv[1] == "add":
        o = dict(a.split("=", 1) for a in sys.argv[2:])
        q = {k: float(o[k]) for k in ("total", "text", "tiou", "crack", "hot", "solar") if k in o}
        if "rank" in o:
            q["rank"] = o["rank"]
        db.setdefault(o["name"], {})["private"] = q
        if "note" in o:
            db[o["name"]]["note"] = o["note"]
        json.dump(db, open(DB, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    render(db)
    print("→ %s（%d 筆 Private 成績）" % (MD, sum(1 for v in db.values() if v.get("private"))))


if __name__ == "__main__":
    main()
