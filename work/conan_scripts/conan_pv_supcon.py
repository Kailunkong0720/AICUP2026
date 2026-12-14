# -*- coding: utf-8 -*-
"""Group-aware supervised contrastive PV panel embedding experiment.

Source labels come from PV-HSD local-box-to-panel mapping. The source holdout is
the existing acquisition-group split. An AICUP-labelled panel archive is used
only for frozen transfer diagnostics; it never selects checkpoints or settings.
"""
import json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import conan_pvpanel_train as T

ARCH = T.ARCH
TEMP = 0.10
K_VALUES = (25,)  # preregister one k; do not tune k on the checkpoint-selection fold
STEPS_PER_EPOCH = 700
EPOCHS = 6
TRAIN_REFERENCE_MAX = 12000
RESULTS = os.environ.get("CONAN_PV_RESULTS", os.path.join(T.BASE, "results"))


def _grouped_indices(y, groups, indices):
    out = {0: {}, 1: {}}
    for i in indices:
        out[int(y[i])].setdefault(str(groups[i]), []).append(int(i))
    return out


def _sample_reference(by, limit, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for cls in (0, 1):
        gs = list(by[cls])
        per = max(1, limit // 2 // max(len(gs), 1))
        selected = []
        for g in gs:
            a = np.asarray(by[cls][g], dtype=np.int64)
            selected.extend(rng.choice(a, size=min(len(a), per), replace=False).tolist())
        if len(selected) > limit // 2:
            selected = rng.choice(np.asarray(selected), size=limit // 2, replace=False).tolist()
        parts.extend(selected)
    return np.asarray(parts, dtype=np.int64)


def _batch_indices(by, rng, groups_per_class=8, items_per_group=2):
    parts = []
    for cls in (0, 1):
        gs = np.asarray(list(by[cls]), dtype=object)
        chosen = rng.choice(gs, size=groups_per_class, replace=len(gs) < groups_per_class)
        for g in chosen:
            a = np.asarray(by[cls][str(g)], dtype=np.int64)
            parts.extend(rng.choice(a, size=items_per_group, replace=len(a) < items_per_group).tolist())
    return np.asarray(parts, dtype=np.int64)


class Projector(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 128))

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


def contrastive_loss(z, labels, groups, instance_ids, temperature=TEMP):
    z = F.normalize(z.float(), dim=1)
    logits = (z @ z.T) / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    same_y = labels[:, None].eq(labels[None, :])
    same_group = groups[:, None].eq(groups[None, :])
    same_instance = instance_ids[:, None].eq(instance_ids[None, :])
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    # Positive pairs are two augmentations of the same crop, or same-class
    # samples from different acquisition groups. Same-class/same-group pairs
    # are omitted to avoid learning acquisition-specific shortcuts.
    positive = (same_instance | (same_y & ~same_group)) & ~eye
    eligible = positive | (~same_y)
    logits = logits.masked_fill(~eligible, -1e4)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    count = positive.sum(1).clamp_min(1)
    return -((log_prob * positive.float()).sum(1) / count).mean()


@torch.no_grad()
def embed(model, projector, X, device="cuda", batch=192):
    model.eval(); projector.eval(); out = []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(np.asarray(X[i:i+batch], np.float32)).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            e = projector(model(x).float())
        out.append(e.float().cpu().numpy())
    return np.concatenate(out)


def knn_scores(ref, ref_y, query, k):
    r = torch.from_numpy(ref).cuda(); q = torch.from_numpy(query).cuda()
    y = torch.from_numpy(ref_y.astype(np.float32)).cuda()
    out = []
    for i in range(0, len(q), 512):
        sims = q[i:i+512] @ r.T
        vals, idx = sims.topk(k, dim=1)
        weights = torch.softmax(vals / 0.07, dim=1)
        out.append((weights * y[idx]).sum(1).cpu().numpy())
    return np.concatenate(out)


def evaluate(model, projector, X, y, groups, ref_idx, k):
    ref = embed(model, projector, X[ref_idx])
    query = embed(model, projector, X)
    p = knn_scores(ref, y[ref_idx], query, k)
    return T.auc(y, p), T.ap(y, p), p


def main(seed=0, epochs=EPOCHS, steps=STEPS_PER_EPOCH):
    os.makedirs(RESULTS, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    data = os.environ.get("CONAN_PV_DATA", T.DATA)
    source = np.load(os.path.join(data, "conan_pv_crops.npz"), allow_pickle=True)
    X = source["X"]; y = source["y"].astype(np.int64); groups = source["grp"].astype(str); val = source["val"].astype(bool)
    ev = np.load(os.path.join(data, "conan_aicup_eval.npz"), allow_pickle=True)
    Xc, yc = ev["Xc"], ev["y"].astype(np.int64); gf = ev["gfold"].astype(np.int64); Xt, tkeys = ev["Xt"], ev["tkeys"]
    tr = np.where(~val)[0]; va = np.where(val)[0]
    by = _grouped_indices(y, groups, tr)
    # Use the identical full source reference bank for validation and test
    # inference. The initial pilot used a 12k bank in validation and all train
    # crops at inference; that mismatch is intentionally removed here.
    train_ref_idx = tr
    print("SupCon group split seed=%d | train=%d (%d pos), val=%d (%d pos), acquisition groups=%d/%d; reference=full train" % (
        seed, len(tr), int(y[tr].sum()), len(va), int(y[va].sum()), len(np.unique(groups[tr])), len(np.unique(groups[va]))), flush=True)

    import timm
    model = timm.create_model(ARCH, pretrained=True, num_classes=0).cuda()
    projector = Projector(model.num_features).cuda()
    opt = torch.optim.AdamW(list(model.parameters()) + list(projector.parameters()), lr=5e-5, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    rng = np.random.default_rng(seed)
    hist = []; best_ap = -1.0; best_k = 25; best_state = None

    for ep in range(epochs):
        model.train(); projector.train(); total = 0.0; t0 = time.time()
        for st in range(steps):
            ix = _batch_indices(by, rng)
            views = []
            for j in ix:
                raw = np.array(X[j], np.float32)
                views.extend([T.augment_view(raw.copy()), T.augment_view(raw.copy())])
            xb = torch.from_numpy(np.stack(views)).cuda()
            labels = torch.from_numpy(np.repeat(y[ix], 2)).long().cuda()
            grp_codes, _ = np.unique(groups[ix], return_inverse=True)
            gmap = {g: j for j, g in enumerate(grp_codes.tolist())}
            g = torch.tensor([gmap[groups[j]] for j in ix for _ in range(2)], device="cuda")
            # Both augmented views of a crop must share an instance id.
            inst = torch.arange(len(ix), device="cuda").repeat_interleave(2)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = projector(model(xb).float())
            loss = contrastive_loss(z, labels, g, inst)
            loss.backward(); torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(projector.parameters()), 2.0)
            opt.step(); sched.step(); total += float(loss.detach())

        row = {"epoch": ep + 1, "loss": total / steps, "sec": time.time() - t0}
        # Evaluate after every epoch; checkpoint choice is only PV-HSD held-out
        # group AP, never AICUP known-set metrics or hidden leaderboard scores.
        ref = embed(model, projector, X[train_ref_idx])
        pv = embed(model, projector, X[va])
        selected = None
        for k in K_VALUES:
            p = knn_scores(ref, y[train_ref_idx], pv, k)
            row["pv_k%d" % k] = [T.auc(y[va], p), T.ap(y[va], p)]
            if selected is None or row["pv_k%d" % k][1] > row["pv_k%d" % selected][1]: selected = k
        row["selected_k"] = selected
        row["aicup"] = {}
        xc_emb = embed(model, projector, Xc)
        pxc = knn_scores(ref, y[train_ref_idx], xc_emb, selected)
        for f in (-1, 0, 1, 2):
            m = gf == f
            if m.any(): row["aicup"][str(f)] = [T.auc(yc[m], pxc[m]), T.ap(yc[m], pxc[m]), int(m.sum()), int(yc[m].sum())]
        print("epoch %d loss %.4f PV heldout %s AICUP folds %s (%.0fs)" % (
            ep + 1, row["loss"], {k: row["pv_k%d" % k] for k in K_VALUES}, row["aicup"], row["sec"]), flush=True)
        hist.append(row)
        if row["pv_k%d" % selected][1] > best_ap:
            best_ap = row["pv_k%d" % selected][1]; best_k = selected
            best_state = ({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                          {k: v.detach().cpu().clone() for k, v in projector.state_dict().items()})

    assert best_state is not None
    model.load_state_dict(best_state[0]); projector.load_state_dict(best_state[1])
    final_ref_idx = np.where(~val)[0]
    final_ref = embed(model, projector, X[final_ref_idx])
    final_ref_y = y[final_ref_idx]
    test_emb = embed(model, projector, Xt)
    scores = knn_scores(final_ref, final_ref_y, test_emb, best_k)
    tag = "supcon_s%d" % seed
    T.to_json(tkeys, scores, os.path.join(RESULTS, "conan_pv_%s_scores.json" % tag))
    torch.save({"model": best_state[0], "projector": best_state[1], "seed": seed, "best_k": best_k,
                "best_pv_val_ap": best_ap, "arch": ARCH}, os.path.join(RESULTS, "conan_pv_%s.pt" % tag))
    with open(os.path.join(RESULTS, "conan_pv_%s_history.json" % tag), "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)
    print("saved %s (best PV AP %.4f, k=%d)" % (tag, best_ap, best_k), flush=True)


if __name__ == "__main__":
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    main(int(args.get("seed", 0)), int(args.get("epochs", EPOCHS)), int(args.get("steps", STEPS_PER_EPOCH)))
