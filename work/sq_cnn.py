# -*- coding: utf-8 -*-
"""12/1 晚 主線：方框標記小 CNN（全卷積、stride 1）提高召回。全自動、不讀排行榜已知集。
正例：sq_marker_hits_f2_t8.json 的方框中心（規則版，抽樣約 9 成真）；24×24 彩色裁切 + 翻轉 / 旋轉 90° / ±1 px 位移 / 亮度抖動。
負例：彩色測試圖面板區域內隨機 24×24（避開所有原始候選 sq_marker_hits_t8.json 中心 8 px 內，降低混入未偵測方框）。
驗證：正例依影像 80/20 切分，回報留出召回 vs 隨機負例誤報率。
推論：整張圖跑全卷積 → 分數圖 → 7×7 局部最大、門檻 → work/sq_cnn_hits.json（[cx, cy, p]）。
用法：python sq_cnn.py [epochs=30] [thr=0.5]
      python sq_cnn.py infer weights=sq_cnn.pt out=sq_cnn_hits.json [thr=0.5]   只推論（不重訓，重現用）
"""
import json, os, random, sys, time
import numpy as np
import cv2
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = 24; HP = P // 2
dev = "cuda" if torch.cuda.is_available() else "cpu"


def load(k):
    return cv2.imdecode(np.fromfile(os.path.join(ROOT, "9_30_test_set", *k.split("/")), np.uint8), 1)


class Net(nn.Module):
    def __init__(s, c=48):
        super().__init__()
        L = []; ch = 3
        for o, k in [(c, 5), (c, 5), (2 * c, 5), (2 * c, 5), (2 * c, 5)]:
            L += [nn.Conv2d(ch, o, k), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]; ch = o
        L += [nn.Conv2d(ch, 1, 4)]
        s.f = nn.Sequential(*L)

    def forward(s, x):
        return s.f(x)


def crop(im, cx, cy, dx=0, dy=0):
    p = cv2.copyMakeBorder(im, P, P, P, P, cv2.BORDER_CONSTANT)
    x, y = int(round(cx)) + P + dx, int(round(cy)) + P + dy
    return p[y - HP:y + HP, x - HP:x + HP]


def main(epochs=30, thr=0.5, pos="sq_marker_hits_f2_t8.json", out="sq_cnn_hits.json", tag="", hardneg=""):
    import color_base
    d, keys, sel, by = color_base.load()
    POS = json.load(open(os.path.join(HERE, pos)))
    RAW = json.load(open(os.path.join(HERE, "sq_marker_hits_t8.json")))
    imgs = sorted(by); random.seed(0); val_imgs = set(random.sample([k for k in imgs if POS.get(k)], max(1, len([k for k in imgs if POS.get(k)]) // 5)))
    cache = {k: load(k) for k in imgs}
    masks = {}
    for k in imgs:
        m = np.zeros(cache[k].shape[:2], np.uint8)
        for j in by[k]:
            cv2.fillPoly(m, [np.round(np.array(sel[k][j]["points"])).astype(np.int32)], 1)
        for h in RAW.get(k, []):
            cv2.circle(m, (int(h[0]), int(h[1])), 8, 0, -1)
        masks[k] = m
    def pos_samples(split):
        X = []
        for k in imgs:
            if (k in val_imgs) != (split == "val"):
                continue
            for h in POS.get(k, []):
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        c = crop(cache[k], h[0], h[1], dx, dy)
                        for r in range(4):
                            X.append(np.rot90(c, r)); X.append(np.rot90(c[:, ::-1], r))
                        if split == "val":
                            break
                    if split == "val":
                        break
        return np.array(X)
    def neg_samples(n, split):
        X = []; ks = [k for k in imgs if (k in val_imgs) == (split == "val")]
        while len(X) < n:
            k = random.choice(ks); ys, xs = np.where(masks[k] > 0)
            i = random.randrange(len(ys)); X.append(crop(cache[k], xs[i], ys[i]))
        return np.array(X)
    Xp, Xn = pos_samples("train"), neg_samples(60000, "train")
    if hardneg:                                                     # 困難負例（暗縫轉角等），每個 ×8 擴增
        HN = json.load(open(os.path.join(HERE, hardneg))); hn = []
        for k in imgs:
            if k in val_imgs:
                continue
            for h in HN.get(k, []):
                c = crop(cache[k], h[0], h[1])
                for r in range(4):
                    hn.append(np.rot90(c, r)); hn.append(np.rot90(c[:, ::-1], r))
        if hn:
            Xn = np.concatenate([Xn, np.array(hn)]); print("困難負例 %d（擴增後）" % len(hn), flush=True)
    Vp, Vn = pos_samples("val"), neg_samples(20000, "val")
    print("訓練 正 %d（擴增後）/ 負 %d；留出 正 %d / 負 %d" % (len(Xp), len(Xn), len(Vp), len(Vn)), flush=True)
    T = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    Xp_t, Xn_t, Vp_t, Vn_t = T(Xp), T(Xn), T(Vp), T(Vn)
    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train(); perm_n = torch.randperm(len(Xn_t)); bs = 512
        for b in range(0, len(Xn_t), bs):
            xn = Xn_t[perm_n[b:b + bs]]
            xp = Xp_t[torch.randint(0, len(Xp_t), (bs // 4,))]
            x = torch.cat([xp, xn]).to(dev)
            x = x * (0.85 + 0.3 * torch.rand(len(x), 1, 1, 1, device=dev))          # 亮度抖動
            y = torch.cat([torch.ones(len(xp)), torch.zeros(len(xn))]).to(dev)
            loss = F.binary_cross_entropy_with_logits(net(x).view(-1), y)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if ep % 5 == 4 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                sp = torch.sigmoid(net(Vp_t.to(dev)).view(-1)).cpu().numpy()
                sn = torch.cat([torch.sigmoid(net(Vn_t[i:i + 4096].to(dev)).view(-1)).cpu() for i in range(0, len(Vn_t), 4096)]).numpy()
            print("ep %d loss %.4f 留出召回 @.5 %.2f @.9 %.2f；隨機負例誤報率 @.5 %.4f @.9 %.5f" % (
                ep + 1, loss.item(), (sp >= .5).mean(), (sp >= .9).mean(), (sn >= .5).mean(), (sn >= .9).mean()), flush=True)
    torch.save(net.state_dict(), os.path.join(HERE, "sq_cnn%s.pt" % tag))
    infer_net(net, imgs, cache, sel, by, thr, out)


def infer_net(net, imgs, cache, sel, by, thr, out):
    """推論：整張圖全卷積 → 分數圖 → 面板區域外歸零 → 7×7 局部最大、門檻 → [cx, cy, p]（訓練與 infer 模式共用，邏輯未變）。"""
    T = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    net.eval(); hits = {}
    with torch.no_grad():
        for k in imgs:
            im = cache[k]; x = T(cv2.copyMakeBorder(im, HP, HP - 1, HP, HP - 1, cv2.BORDER_CONSTANT)[None]).to(dev)
            s = torch.sigmoid(net(x))[0, 0].cpu().numpy()            # 與原圖同大小
            s[masks_full(k, sel, by, im.shape[:2]) == 0] = 0
            loc = (s >= thr) & (s == cv2.dilate(s, np.ones((7, 7), np.uint8)))
            hits[k] = [[int(x_), int(y_), round(float(s[y_, x_]), 3)] for y_, x_ in zip(*np.where(loc))]
    json.dump(hits, open(os.path.join(HERE, out), "w"))
    print("推論完成：方框 %d 個（門檻 %.2f），%d 張圖" % (sum(len(v) for v in hits.values()), thr, sum(1 for v in hits.values() if v)), flush=True)


def infer(weights="sq_cnn.pt", thr=0.5, out="sq_cnn_hits.json"):
    """只推論（12/1 晚 fork 加，供重現）：載入既有權重、不重訓。"""
    import color_base
    d, keys, sel, by = color_base.load()
    imgs = sorted(by); cache = {k: load(k) for k in imgs}
    net = Net().to(dev)
    net.load_state_dict(torch.load(os.path.join(HERE, weights), map_location=dev, weights_only=True))
    print("infer：%s（%s）" % (weights, dev), flush=True)
    infer_net(net, imgs, cache, sel, by, thr, out)


def masks_full(k, sel, by, shape):
    m = np.zeros(shape, np.uint8)
    for j in by[k]:
        cv2.fillPoly(m, [np.round(np.array(sel[k][j]["points"])).astype(np.int32)], 1)
    return cv2.dilate(m, np.ones((5, 5), np.uint8))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "infer":
        # python sq_cnn.py infer weights=sq_cnn.pt out=sq_cnn_hits.json [thr=0.5]
        o = dict(a.split("=", 1) for a in sys.argv[2:])
        infer(o.get("weights", "sq_cnn.pt"), float(o.get("thr", 0.5)), o.get("out", "sq_cnn_hits.json"))
        sys.exit(0)
    o = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(o.get("epochs", 30)), float(o.get("thr", 0.5)), o.get("pos", "sq_marker_hits_f2_t8.json"), o.get("out", "sq_cnn_hits.json"), o.get("tag", ""), o.get("hardneg", ""))
