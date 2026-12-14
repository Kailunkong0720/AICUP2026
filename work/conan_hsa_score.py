# -*- coding: utf-8 -*-
"""conan-gpu 11/27：HuggingFace「RenatoSpessotto/thermal-pv-hotspots-assimilation」（DINOv3-B/16 凍結 + 邏輯迴歸頭，
跨相機 PV hotspot 偵測，有專給「只有偽彩色」影像的頭 R0）套到彩色 IR 測試面板（只用 CPU）。
來源：程式 https://github.com/renatospessotto/thermal-pv-hotspots-assimilation （D:\\AICUP_ext\\thermal-pv-hotspots-assimilation\\code，
已讀過；這裡只重寫需要的公式，權重從 safetensors 讀），骨幹用 timm 的 vit_base_patch16_dinov3.lvd1689m（同一份 Meta 權重、不需 token）。
每張圖（640×512 → 8×8 px 格 64×80）：
  R0 ：相機偽彩色 → DINOv3 特徵（放大 2 倍）→ PCA → 頭 R0（作者對「只有偽彩色」影像的預設）
  R2G：我們的色階反推灰階 G（ir_color.normalize_ir，同 dt_feats）→ 作者的 ΔT_z（減 9×9 局部面板背景中位數、除以面板殘差 MAD）
       → inferno 固定調色盤 → DINOv3 → 頭 R2（作者跨相機最好的表示，不含元資料項）
  R4G：同 R2G 特徵 + 頭 R4（偏差 + 卡爾曼增益項；缺幾何 / 時間旗標 = 1，MAD 項設 0 中性）
  R2L：同 R2G，但 ΔT_z 用作者 level-C 的亮度（luminance）
  dzG：只用 ΔT_z（G）每格最大值（純物理，對照）
面板遮罩用我們的面板多邊形（preds_test_selTC_consq_best.json，SE.known() 的彩色面板，和 dt_feats 同一組面板序號）。
每片面板分數 = 面板內各格（格中心在多邊形內）logit 的最大值。
輸出 work/conan_hsa_<變體>_scores.json；每張圖的格子圖快取在 D:\\AICUP_ext\\thermal-pv-hotspots-assimilation\\maps\\。
用法：python conan_hsa_score.py [n=0（只跑前 n 張，測速用）]
"""
import json, os, sys, time
import numpy as np
import cv2
import torch
import torch.nn.functional as Fnn
import matplotlib
from safetensors.torch import load_file

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
from ext_path import ext
EXT = ext("thermal-pv-hotspots-assimilation", r"D:\AICUP_ext\thermal-pv-hotspots-assimilation")   # 12/10：套件內優先
MODEL = os.path.join(EXT, "code", "modelo")
MAPS = os.path.join(EXT, "maps")
CEL = 8
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
LUT = (matplotlib.colormaps["inferno"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
VARS = ["r0", "r2g", "r4g", "r2l", "dzg"]


class HSA:
    def __init__(self):
        import timm
        self.cfg = json.load(open(os.path.join(MODEL, "config.json"), encoding="utf-8"))
        self.pca = load_file(os.path.join(MODEL, "pca.safetensors"))
        self.painel = load_file(os.path.join(MODEL, "painel.safetensors"))
        self.heads = {c: load_file(os.path.join(MODEL, "cabeca_%s.safetensors" % c)) for c in ("R0", "R2", "R4")}
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"      # 11/27 使用者同意用本機 GPU（fp32，結果同 CPU）
        self.bb = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0).eval().to(self.dev)
        self.p = 16

    @torch.no_grad()
    def features(self, rgb, escala, gh, gw):
        """= modelo.Modelo.features：rgb uint8 → 放大 escala 倍（取 16 的倍數）→ ImageNet 正規化 → 最後一層 patch token → 內插到格子。"""
        p = self.p
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float().div(255)
        H2, W2 = max(p, round(rgb.shape[0] * escala / p) * p), max(p, round(rgb.shape[1] * escala / p) * p)
        x = Fnn.interpolate(x, size=(H2, W2), mode="bilinear", align_corners=False)
        x = ((x - MEAN) / STD).to(self.dev)
        nh, nw = H2 // p, W2 // p
        tok = self.bb.forward_features(x)[:, -nh * nw:, :]          # 去掉 CLS + 4 個 register（同 HF last_hidden_state[:, -nh*nw:]）
        mapa = tok.float().cpu().reshape(1, nh, nw, -1).permute(0, 3, 1, 2)
        cel = Fnn.interpolate(mapa, size=(gh, gw), mode="bilinear", align_corners=False)
        return cel[0].permute(1, 2, 0).reshape(gh * gw, -1)

    def proj(self, f, v):
        return (f - self.pca[v + "_mu"]) @ self.pca[v + "_V"]

    def logit(self, head, fp, P=None, dz=None, temC=0.0):
        t = self.heads[head]; termos = self.cfg["cabecas"][head]["termos"]
        s = ((fp - t["mu"]) / t["sd"]) @ t["lin_w"] + t["lin_b"]
        if "vies" in termos:
            s = s + torch.as_tensor(P) @ t["beta"]
        if "ganho" in termos:
            Pt = torch.as_tensor(P)
            K = self.cfg["K_max"] * torch.sigmoid(-(t["a_obs"] + Pt @ t["b_obs"]))
            s = s + K * torch.as_tensor(np.clip(dz, -5, 20), dtype=torch.float32) * temC
        return s.numpy()

    def prob_panel(self, f0):
        p = self.painel
        return torch.sigmoid(((f0 - p["mu"]) / p["sd"]) @ p["lin_w"] + p["lin_b"]).numpy()


def mapa_z(T, pcel, janela=9, floor=0.5):
    """= _transformacoes.mapa_z（pcel = 格子層級的面板布林）；floor = MAD 下限（作者 level C 用 0.5）。"""
    h, w = T.shape; gh, gw = pcel.shape; k = 4
    Hp, Wp = gh * CEL, gw * CEL
    Tq = np.pad(T, ((0, Hp - h), (0, Wp - w)), mode="edge")
    pm = np.kron(pcel, np.ones((CEL, CEL), dtype=bool))
    Tp = Tq.reshape(Hp // k, k, Wp // k, k).mean(axis=(1, 3))
    pk = pm.reshape(Hp // k, k, Wp // k, k).mean(axis=(1, 3)) >= 0.5
    Tm = np.where(pk, Tp, np.nan)
    r = janela // 2
    jan = np.lib.stride_tricks.sliding_window_view(np.pad(Tm, r, constant_values=np.nan), (janela, janela))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        fundo = np.nanmedian(jan.reshape(jan.shape[0], jan.shape[1], -1), axis=-1)
        ref = np.nanmedian(Tm) if pk.any() else np.median(Tp)
    fundo = np.repeat(np.repeat(np.where(np.isfinite(fundo), fundo, ref), k, axis=0), k, axis=1)[:h, :w]
    res = T - fundo
    vals = res[pm[:h, :w]] if pm[:h, :w].sum() > 500 else res.ravel()
    mad = 1.4826 * float(np.median(np.abs(vals - np.median(vals)))) + floor
    return (res / mad).astype(np.float32), mad


def pintar(z, faixa):
    lo, hi = faixa
    return LUT[np.clip((z - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)]


def main(nmax=0):
    import syn_eval as SE
    from ir_color import normalize_ir
    torch.set_num_threads(max(4, (os.cpu_count() or 8) - 4))
    os.makedirs(MAPS, exist_ok=True)
    C_, d, keys, sel, by, KT, KF = SE.known()
    m = None   # 12/10：格子圖快取齊全時不需要載入 DINOv3（第一張缺快取的圖才建立模型）；分數只由格子圖算出，結果不變
    # R4 預測項（level B：無幾何、無時間；MAD 項 0 = 中性，因為我們的 G 不是 °C）
    P4 = np.array([0, 0, 0, 0, 0, 1, 1, 0], np.float32)
    out = {v: {} for v in VARS}
    imgs = sorted(by)[:nmax] if nmax else sorted(by)
    t0 = time.time(); pan_agree = []
    for n, k in enumerate(imgs):
        cache = os.path.join(MAPS, k.replace("/", "_") + ".npz")
        bgr = cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]; gh, gw = -(-h // CEL), -(-w // CEL)
        # 我們的面板 → 格子遮罩 + 每片面板的格子索引
        pmask = np.zeros((h, w), np.uint8); cells = {}
        cy, cx = np.mgrid[0:gh, 0:gw]; cy = np.minimum(cy * CEL + CEL // 2, h - 1); cx = np.minimum(cx * CEL + CEL // 2, w - 1)
        for j in by[k]:
            poly = np.round(np.array(sel[k][j]["points"])).astype(np.int32)
            mj = np.zeros((h, w), np.uint8); cv2.fillPoly(mj, [poly], 1); pmask |= mj
            idx = np.flatnonzero(mj[cy, cx].ravel())
            if idx.size == 0:
                c = poly.mean(0); idx = np.array([int(min(c[1] // CEL, gh - 1)) * gw + int(min(c[0] // CEL, gw - 1))])
            cells[j] = idx
        pcel = cv2.resize(pmask.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) >= 0.5
        if os.path.exists(cache):
            z_ = np.load(cache); maps = {v: z_[v] for v in VARS}
        else:
            if m is None:
                m = HSA(); cfg = m.cfg; esc = cfg["escala"]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            G = cv2.cvtColor(normalize_ir(bgr), cv2.COLOR_BGR2GRAY).astype(np.float32)
            L = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            f0 = m.features(rgb, esc, gh, gw)
            pan_agree.append(float(((m.prob_panel(f0).reshape(gh, gw) >= cfg["painel_limiar"]) == pcel).mean()))
            zG, madG = mapa_z(G, pcel, cfg["janela_fundo"]); zL, madL = mapa_z(L, pcel, cfg["janela_fundo"])
            dzG = zG.reshape(gh, CEL, gw, CEL).max(axis=(1, 3)).ravel() if zG.shape == (gh * CEL, gw * CEL) else \
                cv2.resize(zG, (gw * CEL, gh * CEL)).reshape(gh, CEL, gw, CEL).max(axis=(1, 3)).ravel()
            f2G = m.features(pintar(zG, cfg["z_faixa"]), esc, gh, gw)
            f2L = m.features(pintar(zL, cfg["z_faixa"]), esc, gh, gw)
            maps = {"r0": m.logit("R0", m.proj(f0, "R0")),
                    "r2g": m.logit("R2", m.proj(f2G, "R2")),
                    "r4g": m.logit("R4", m.proj(f2G, "R2"), P4, dzG, 1.0),
                    "r2l": m.logit("R2", m.proj(f2L, "R2")),
                    "dzg": dzG}
            np.savez_compressed(cache, **{v: np.asarray(maps[v], np.float32) for v in VARS}, pcel=pcel)
        for v in VARS:
            mp = np.asarray(maps[v]).ravel()
            out[v][k] = {str(j): round(float(mp[cells[j]].max()), 5) for j in by[k]}
        if n < 3 or (n + 1) % 20 == 0:
            print("%d/%d %s（%.0f s；面板遮罩和作者面板頭一致 %.3f）" % (n + 1, len(imgs), k, time.time() - t0,
                                                         np.mean(pan_agree) if pan_agree else float("nan")), flush=True)
    if not nmax:
        for v in VARS:
            json.dump(out[v], open(os.path.join(HERE, "conan_hsa_%s_scores.json" % v), "w"))
        print("→ work/conan_hsa_{%s}_scores.json（%d 張、%d 片，%.0f s）" % (",".join(VARS), len(imgs),
                                                                    sum(len(x) for x in out["r0"].values()), time.time() - t0), flush=True)


if __name__ == "__main__":
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("n", 0)))
