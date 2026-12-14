"""Group-held-out OOF check of track-level (multi-view) hotspot decisions.  No model is trained.

Per-view score = the incumbent submission's blend (0.743 * incumbent_rank + 0.257 * pairwise rank, the
alpha-25.7 policy that produced the best AIDEA file).  Tracks come from registering frames of the same
acquisition group and linking GT module polygons (multiview_train_study.py).  The pre-declared rule:
track score = mean of its views' scores; every view of a track receives the track score (ties broken by
the view's own score).  Both arms select the same global quota (900 / 16,377 of the rows) and the same
incumbent policy (protected core 790/900 by claude rank, pool 1,400/16,377).
"""
import collections, os, pickle, sys
import numpy as np
from sklearn.metrics import average_precision_score

R = __import__("os").path.join(__import__("codex_paths").CODEX, "results")
CACHE = __import__("os").path.join(__import__("codex_paths").CODEX, "cache", "multiview_train")
ALPHA = 0.257
QUOTA_SHARE, POOL_SHARE, PROTECTED_SHARE = 900 / 16377, 1400 / 16377, 790 / 900


def rank01(x):
    o = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return o / max(len(x) - 1, 1)


def select_plain(score, quota):
    return np.argsort(-score, kind="stable")[:quota]


def select_policy(guard, score, quota):
    n = len(score)
    core = min(quota, round(quota * PROTECTED_SHARE))
    pool = max(core, min(n, round(n * POOL_SHARE)))
    g = np.argsort(-guard, kind="stable")
    avail = g[core:pool]
    return np.r_[g[:core], avail[np.argsort(-score[avail], kind="stable")[:quota - core]]]


def main():
    base = np.load(os.path.join(R, "pv_palette_incumbent_plus_context_oof_ranks.npz"))
    meta = np.load(os.path.join(R, "pv_size_conditional_rank_oof_features.npz"))
    pair = np.load(os.path.join(R, "pv_pairwise_seed_consensus_oof_scores.npz"))
    y = meta["y"].astype(int)
    ids = meta["ids"].astype(str)
    folds = meta["fold_ids"].astype(int)
    assert (base["y"] == y).all() and (pair["y"] == y).all()
    view = (1 - ALPHA) * base["incumbent_rank"] + ALPHA * pair["mean_seed_rank"].astype(np.float64)
    guard = base["claude_rank"].astype(np.float64)
    occ = collections.defaultdict(int)
    keys = []
    for f in ids:
        keys.append((f, occ[f]))
        occ[f] += 1
    comp = {}
    for fn in os.listdir(CACHE):
        comp.update(pickle.load(open(os.path.join(CACHE, fn), "rb"))["comp"])
    track = np.array([hash(comp[k]) if k in comp else hash(("single",) + k) for k in keys])
    covered = np.array([k in comp for k in keys])
    # track statistics
    tsize = collections.Counter(track)
    multi = np.array([tsize[t] > 1 for t in track])
    print(f"OOF rows {len(y)}, rows with a registered group {covered.mean():.1%}, rows in multi-view tracks {multi.mean():.1%}")
    # track-mean score
    sums, cnts = collections.defaultdict(float), collections.Counter()
    for t, s in zip(track, view):
        sums[t] += s
        cnts[t] += 1
    tmean = np.array([sums[t] / cnts[t] for t in track])
    track_score = tmean + 1e-6 * view                # tie-break by own score
    quota = round(len(y) * QUOTA_SHARE)
    arms = {"single-view": view, "track-mean": track_score}
    print(f"quota {quota} of {len(y)} rows, positives {y.sum()}")
    for name, s in arms.items():
        for pol in ("plain", "policy"):
            sel = select_plain(s, quota) if pol == "plain" else select_policy(guard, s, quota)
            hits = y[sel]
            per_fold = [int(hits[folds[sel] == k].sum()) for k in range(3)]
            print(f"  {name:12s} {pol:6s}: hits {int(hits.sum()):4d}/{quota}  folds {per_fold}")
        aps = [average_precision_score(y[folds == k], s[folds == k]) for k in range(3)]
        print(f"  {name:12s} AP by fold {np.round(aps, 4).tolist()}")


if __name__ == "__main__":
    main()
