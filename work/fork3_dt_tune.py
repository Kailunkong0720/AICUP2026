# -*- coding: utf-8 -*-
"""[fork-3] dt 主線的系統化調整與巢狀候選（11/27 晚）。
候選順序同 work/add_only2.cand_list（保護公式換進清單 head 依 g 排序 + 公式分數 tail），但 g 可自訂：
  g = Σ w_i · rank(field_i)（預設 = ½ rank(hot_pdg) + ½ rank(dt_peak) = HDTA）
base 一律 submission_AUTO_OBBT_EOP_FF26LI.json（HDTA 曲線的基礎）。
評估（只評估、不選片）：和 HDTA 清單的重疊、各段（1–60 / 61–80 / 81–100）中排行榜反推已知假的數量。
巢狀候選：keep = HDTA 前 K 片（預設 60）+ 新清單中不在 HDTA 前 K 的前 (n − K) 片 → 上傳後和 HDTA80 相減 = 「最後一段」的好壞。
用法：
  python fork3_dt_tune.py report                    一次比較所有預先定義的變體
  python fork3_dt_tune.py build name=<變體> keep=60 n=80 out=<檔名>
  python fork3_dt_tune.py review field=<分數檔> [mode=pdg|dt|only]   審查新分數（例如 fork-2 新模型）
"""
import collections, hashlib, json, os, sys
import numpy as np
import syn_eval as SE, pdg3_build as P
from fs_eval import color_hot
from pdg_blend import rank01

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
BASE = "submission_AUTO_OBBT_EOP_FF26LI.json"
_C = {}


def ctx():
    if not _C:
        C_, d, keys, sel, by, KT, KF = SE.known()
        S = json.load(open(os.path.join(ROOT, BASE), encoding="utf-8"))
        cur, kj2obj = color_hot(S, d, sel, by)
        mix = np.array([sel[k][j]["mix"] for k, j in keys]); o = np.argsort(-mix, kind="stable")
        mr = np.empty(len(keys), int); mr[o] = np.arange(1, len(keys) + 1)
        _C.update(d=d, keys=keys, sel=sel, KT=KT, KF=KF, cur=cur, kj2obj=kj2obj, mix=mix, mr=mr,
                  conf=np.array([d[k][j]["conf"] for k, j in keys]),
                  pdg=np.array([d[k][j]["hot_pdg"] for k, j in keys]))
    return _C


def field(name):
    c = ctx()
    if name in ("hot_pdg", "an_knn", "hot_cnx", "hot_cc", "hot_cons", "mix"):
        if name == "mix":
            return c["mix"]
        return np.array([c["d"][k][j].get(name, np.nan) for k, j in c["keys"]], float)
    f = json.load(open(os.path.join(HERE, name)))
    return np.array([f[k][str(j)] for k, j in c["keys"]], float)


def cand_list(g, pool=1400, w=0.25, protect=790):
    c = ctx(); d, keys, sel, cur, kj2obj, mr, conf = c["d"], c["keys"], c["sel"], c["cur"], c["kj2obj"], c["mr"], c["conf"]
    rep = P.select(d, sel, keys, c["pdg"], pool=pool); nxt = P.select(d, sel, keys, g, w=w, pool=pool)
    gi = {x: v for x, v in zip(keys, rank01(g))}
    head = sorted((nxt - rep) - cur, key=lambda x: -gi[x])
    s_ = (1 - w) * rank01(c["mix"]) + w * rank01(g)
    hs = set(head)
    tail = [keys[n] for n in np.argsort(-s_, kind="stable")
            if protect < mr[n] <= pool and conf[n] >= 0.65 and keys[n] not in cur and keys[n] not in rep and keys[n] not in hs and keys[n] in kj2obj]
    return head + tail


def gate_list(tau, pool=1400, protect=790):
    """GATE 變體（11/27，HDTA 分段命中率和主版本名次中位相關 −0.76 → 越接近第 900 名的切點越可能是真的；
    HDTA60U 顯示 dt 低的邊界片只有 14% 真 → 兩者都要）：池內（主版本名次 protect < r ≤ pool、偵測信心 ≥ 0.65、
    不在現有選片 / 重現公式選片）且 dt_peak ≥ tau 的面板，依主版本名次由近到遠排。tau 事先定為 HDTA 前 100 片 dt 的最小值（0.447）。"""
    c = ctx(); keys, mr, conf, cur, kj2obj = c["keys"], c["mr"], c["conf"], c["cur"], c["kj2obj"]
    rep = P.select(c["d"], c["sel"], keys, c["pdg"], pool=pool); dt = field(PD)
    return [keys[n] for n in np.argsort(mr, kind="stable") if protect < mr[n] <= pool and conf[n] >= 0.65 and dt[n] >= tau
            and keys[n] not in cur and keys[n] not in rep and keys[n] in kj2obj]


def get_list(name):
    v = VARIANTS[name]
    if "gate" in v:
        return gate_list(v["gate"], pool=v.get("pool", 1400))
    return cand_list(g_of(v["g"]), pool=v.get("pool", 1400))


def g_of(spec):
    """spec = [(欄位, 權重), ...] → Σ w · rank(欄位)。"""
    return sum(wt * rank01(np.nan_to_num(field(f), nan=-9)) for f, wt in spec)


PD = "dt_dt_peak_scores.json"
VARIANTS = {
    "HDTA": dict(g=[("hot_pdg", .5), (PD, .5)]),
    # 1. dt 百分位
    "P90": dict(g=[("hot_pdg", .5), ("fork3_dt_p90_scores.json", .5)]),
    "P95": dict(g=[("hot_pdg", .5), ("fork3_dt_p95_scores.json", .5)]),
    "P99": dict(g=[("hot_pdg", .5), ("fork3_dt_p99_scores.json", .5)]),
    "P995": dict(g=[("hot_pdg", .5), ("fork3_dt_p995_scores.json", .5)]),
    "PMAX": dict(g=[("hot_pdg", .5), ("fork3_dt_max_scores.json", .5)]),
    "TOP5": dict(g=[("hot_pdg", .5), ("fork3_dt_top5_scores.json", .5)]),
    "A3": dict(g=[("hot_pdg", .5), ("fork3_dt_a3_scores.json", .5)]),
    # 2. g 的組合方式
    "W25": dict(g=[("hot_pdg", .75), (PD, .25)]),
    "W75": dict(g=[("hot_pdg", .25), (PD, .75)]),
    "DTONLY": dict(g=[(PD, 1.0)]),
    "KNN": dict(g=[("hot_pdg", 1 / 3), (PD, 1 / 3), ("an_knn", 1 / 3)]),
    "CNX": dict(g=[("hot_pdg", 1 / 3), (PD, 1 / 3), ("hot_cnx", 1 / 3)]),
    "DTKNN": dict(g=[(PD, .5), ("an_knn", .5)]),
    "MIXDT": dict(g=[("mix", .5), (PD, .5)]),
    # 3. 候選池
    "POOL1200": dict(g=[("hot_pdg", .5), (PD, .5)], pool=1200),
    "POOL1600": dict(g=[("hot_pdg", .5), (PD, .5)], pool=1600),
    # 4. 主版本名次優先 + dt 門檻
    "GATE": dict(gate=0.447),
}


def seg_eval(L, ref):
    c = ctx(); KF, KT = c["KF"], c["KT"]; rs = set(ref)
    out = []
    for a, b in ((0, 60), (60, 80), (80, 100), (100, 150)):
        s = L[a:b]
        out.append("%d–%d：已知假 %d、已知真 %d、∈HDTA前80 %d" % (a + 1, b, len(set(s) & KF), len(set(s) & KT), len(set(s) & set(ref[:80]))))
    return "｜".join(out)


def report():
    ref = cand_list(g_of(VARIANTS["HDTA"]["g"]))
    print("HDTA 清單長 %d；%s" % (len(ref), seg_eval(ref, ref)))
    for name, v in VARIANTS.items():
        if name == "HDTA":
            continue
        L = get_list(name)
        ov80 = len(set(L[:80]) & set(ref[:80])); ov60 = len(set(L[:60]) & set(ref[:60]))
        nest = [x for x in L if x not in set(ref[:60])][:20]
        print("%-9s 長 %4d｜前60 重疊 %2d、前80 重疊 %2d｜巢狀末段 20 片：已知假 %d（HDTA 61–80：%d）｜%s" % (
            name, len(L), ov60, ov80, len(set(nest) & ctx()["KF"]), len(set(ref[60:80]) & ctx()["KF"]), seg_eval(L, ref)), flush=True)


def build(name, keep, n, out):
    c = ctx()
    ref = cand_list(g_of(VARIANTS["HDTA"]["g"]))
    L = get_list(name)
    head = ref[:keep]; hs = set(head)
    adds = head + [x for x in L if x not in hs][:n - keep]
    S = json.load(open(os.path.join(ROOT, BASE), encoding="utf-8"))
    reasons = collections.Counter(S[kk][i].get("reason") for x in c["cur"] for kk, i in [c["kj2obj"][x]])
    reason = reasons.most_common(1)[0][0]
    for x in adds:
        kk, i = c["kj2obj"][x]; S[kk][i] = {"label": "hotspot", "points": S[kk][i]["points"], "reason": reason}
    path = os.path.join(ROOT, out)
    json.dump(S, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    new = adds[keep:]
    print("%s keep=%d n=%d → %s（SHA-256 %s）｜和 HDTA80 重疊 %d / %d｜換掉 HDTA 61–%d 的 %d 片｜新末段已知假 %d（HDTA 末段 %d）" % (
        name, keep, n, out, hashlib.sha256(open(path, "rb").read()).hexdigest().upper(), len(set(adds) & set(ref[:80])), len(adds),
        80, len(set(ref[keep:80]) - set(adds)), len(set(new) & c["KF"]), len(set(ref[keep:80]) & c["KF"])))


HDTA_PREC = {(0, 10): .29, (10, 20): .46, (20, 30): .35, (30, 40): .46, (40, 60): .60, (60, 80): .40, (80, 100): .34}  # 主線由 Public 相減推得


def review(fieldname, mode="pdg"):
    """審查新分數（例如 fork-2 的新模型）：g = ½ rank(hot_pdg) + ½ rank(新分數)（mode=pdg）或 ½ rank(dt) + ½ rank(新分數)（mode=dt）
    或 rank(新分數) 單獨（mode=only），走同一套只加清單；印和 HDTA 的重疊、每 20 片段的主版本名次中位 / dt 中位
    （HDTA 分段命中率和名次中位相關 −0.76：越接近 900 越好），以及「落在 HDTA 前 100 的部分」依 HDTA 分段命中率的預期真片數。"""
    c = ctx(); idx = {x: n for n, x in enumerate(c["keys"])}; dt = field(PD); mr = c["mr"]
    ref = cand_list(g_of(VARIANTS["HDTA"]["g"]))
    pos = {x: i for i, x in enumerate(ref[:100])}
    spec = {"pdg": [("hot_pdg", .5), (fieldname, .5)], "dt": [(PD, .5), (fieldname, .5)], "only": [(fieldname, 1.0)]}[mode]
    L = cand_list(g_of(spec))
    print("%s（mode=%s）清單長 %d｜前 80 和 HDTA80 重疊 %d" % (fieldname, mode, len(L), len(set(L[:80]) & set(ref[:80]))))
    for a in range(0, 100, 20):
        seg = L[a:a + 20]; ii = [idx[x] for x in seg]
        known = [x for x in seg if x in pos]
        ep = sum(next(p for (lo, hi), p in HDTA_PREC.items() if lo <= pos[x] < hi) for x in known)
        print("  %3d–%3d：名次中位 %4.0f、dt 中位 %.3f｜在 HDTA 前 100 的 %2d 片預期真 %.1f（其餘 %d 片未知）" % (
            a + 1, a + 20, np.median(mr[ii]), np.median(dt[ii]), len(known), ep, len(seg) - len(known)))
    for a, b in ((0, 60), (60, 80)):
        ii = [idx[x] for x in ref[a:b]]
        print("  （HDTA %d–%d：名次中位 %4.0f、dt 中位 %.3f）" % (a + 1, b, np.median(mr[ii]), np.median(dt[ii])))


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "report":
        report()
    elif sys.argv[1] == "review":
        review(o["field"], o.get("mode", "pdg"))
    else:
        build(o["name"], int(o.get("keep", 60)), int(o.get("n", 80)), o["out"])
