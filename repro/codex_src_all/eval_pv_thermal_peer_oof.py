"""Evaluate per-panel thermal contrast relative to same-image neighbors.

This is an OOF-only, label-free feature probe. It preserves the incumbent
790-core / 1,400-pool / fixed-hotspot-quota policy and reads source annotations
without modifying the source tree.
"""
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__import__("codex_paths").CODEX)
SOURCE = Path(__import__("codex_paths").AICUP)
WORK = SOURCE / "work"
LABELS = SOURCE / "9_16_train_set" / "train" / "IR" / "label"
RESULTS = ROOT / "results"
CACHE = ROOT / "cache" / "pv_color_panel_views_v1.npz"
RANKS = RESULTS / "pv_palette_incumbent_plus_context_oof_ranks.npz"
RATE = 900 / 16377
CORE_SHARE = 790 / 900
POOL_SHARE = 1400 / 16377


def rank01(x):
    x = np.asarray(x, dtype=np.float64)
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1)


def select(y, guard, incumbent, candidate, alpha, fold_ids):
    k = max(1, round(len(y) * RATE))
    core = min(k, round(k * CORE_SHARE))
    pool = max(core, min(len(y), round(len(y) * POOL_SHARE)))
    order = np.argsort(-guard, kind="stable")
    available = order[core:pool]
    score = (1 - alpha) * incumbent + alpha * candidate
    selected = np.r_[order[:core], available[np.argsort(-score[available], kind="stable")[:k - core]]]
    return {
        "tp": int(y[selected].sum()), "quota": int(k),
        "fold_tp": [int(y[selected[fold_ids[selected] == f]].sum()) for f in range(3)],
        "entered_tp": int(y[np.setdiff1d(selected, order[:core], assume_unique=False)].sum()),
    }


def ap_score(y, score):
    order = np.argsort(-score, kind="stable")
    yy = y[order]
    if yy.sum() == 0:
        return None
    precision = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    return float((precision * yy).sum() / yy.sum())


def polygon_center(poly):
    rect = cv2.minAreaRect(np.asarray(poly, dtype=np.float32))
    return np.asarray(rect[0], dtype=np.float64), float(max(1.0, min(rect[1])))


def per_image_peer_features(peaks, centers, short_sides):
    n = len(peaks)
    relative = np.zeros(n, dtype=np.float64)
    robust_z = np.zeros(n, dtype=np.float64)
    local_pct = np.zeros(n, dtype=np.float64)
    if n < 2:
        return relative, robust_z, local_pct
    center = np.asarray(centers, dtype=np.float64)
    scale = max(float(np.median(short_sides)), 1.0)
    dist = np.linalg.norm(center[:, None, :] - center[None, :, :], axis=-1) / scale
    np.fill_diagonal(dist, np.inf)
    k = min(8, n - 1)
    nn = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
    for i in range(n):
        peers = peaks[nn[i]]
        med = float(np.median(peers))
        mad = float(np.median(np.abs(peers - med)))
        relative[i] = peaks[i] - med
        robust_z[i] = (peaks[i] - med) / (1.4826 * mad + 0.05)
        local_pct[i] = (np.sum(peers < peaks[i]) + 0.5 * np.sum(peers == peaks[i])) / len(peers)
    return relative, robust_z, local_pct


def main():
    cache = np.load(CACHE, allow_pickle=False)
    X = cache["X_color"]
    y = cache["y"].astype(np.uint8)
    ids = cache["ids"].astype(str)
    foldmap = json.loads((WORK / "folds.json").read_text(encoding="utf-8"))
    rank_data = np.load(RANKS, allow_pickle=False)
    # Rebuild annotation order and panel geometry, validating row alignment as
    # we go. This prevents neighbor features from drifting across polygons.
    expected_ids, expected_y = [], []
    peers_by_id = {}
    peak_all = np.empty(len(y), dtype=np.float32)
    cursor = 0
    for label_path in sorted(LABELS.glob("*.json")):
        ident = label_path.stem
        d = json.loads(label_path.read_text(encoding="utf-8"))
        shapes = [s for s in d["shapes"] if len(s.get("points", [])) >= 3]
        yy = np.asarray([int(s["label"] == "hotspot") for s in shapes], dtype=np.uint8)
        n = len(shapes)
        if not np.all(ids[cursor:cursor+n] == ident):
            raise RuntimeError(f"cached row order does not align at {ident}")
        if not np.array_equal(y[cursor:cursor+n], yy):
            raise RuntimeError(f"cached labels do not align at {ident}")
        # Only read the already cached pseudo-color crops; no source image writes.
        g = np.asarray(X[cursor:cursor+n, 2, 4:-4, 4:-4], dtype=np.float32)
        med = np.median(g, axis=(1, 2))
        q995 = np.quantile(g, 0.995, axis=(1, 2))
        std = g.std(axis=(1, 2)) + 1e-5
        peaks = (q995 - med) / std
        peak_all[cursor:cursor+n] = peaks
        geo = [polygon_center(s["points"]) for s in shapes]
        centers = [v[0] for v in geo]
        shorts = [v[1] for v in geo]
        peers_by_id[ident] = (cursor, n, peaks.copy(), centers, shorts)
        expected_ids.extend([ident] * n)
        expected_y.extend(yy.tolist())
        cursor += n
    if cursor != len(y) or not np.array_equal(ids, np.asarray(expected_ids, dtype=str)):
        raise RuntimeError(f"annotation alignment failed: {cursor}/{len(y)}")

    peer_raw = {"neighbor_residual": np.zeros(len(y)), "neighbor_robust_z": np.zeros(len(y)), "neighbor_percentile": np.zeros(len(y))}
    for ident, (start, n, peaks, centers, shorts) in peers_by_id.items():
        rel, z, pct = per_image_peer_features(peaks, centers, shorts)
        peer_raw["neighbor_residual"][start:start+n] = rel
        peer_raw["neighbor_robust_z"][start:start+n] = z
        peer_raw["neighbor_percentile"][start:start+n] = pct

    folds = []
    fold_arrays = []
    for fi, fold in enumerate(("0", "1", "2")):
        m = np.isin(ids, foldmap[fold])
        folds.append({"mask": m, "n": int(m.sum()), "positive": int(y[m].sum())})
        fold_arrays.append(np.full(int(m.sum()), fi, dtype=np.uint8))
    fold_ids = np.concatenate(fold_arrays)
    for feat, values in peer_raw.items():
        chunks = []
        for f in ("0", "1", "2"):
            chunks.append(rank01(values[np.isin(ids, foldmap[f])]))
        peer_raw[feat] = np.concatenate(chunks)
    # The existing score arrays are already in the same concatenated fold order.
    if len(fold_ids) != len(rank_data["y"]):
        raise RuntimeError("OOF fold count does not match saved rank scores")

    labels = rank_data["y"].astype(np.uint8)
    guard = rank_data["claude_rank"].astype(np.float64)
    incumbent = rank_data["incumbent_rank"].astype(np.float64)
    context = rank_data["context_rank"].astype(np.float64)
    if not np.array_equal(labels, np.concatenate([y[np.isin(ids, foldmap[f])] for f in ("0", "1", "2")])):
        raise RuntimeError("fold-concatenated feature order mismatch")

    baseline = select(labels, guard, incumbent, incumbent, 0.0, fold_ids)
    rows = {}
    for feat, candidate in peer_raw.items():
        rows[feat] = {
            str(a): select(labels, guard, incumbent, candidate, a, fold_ids)
            for a in (0.02, 0.05, 0.10, 0.20)
        }
    combos = {}
    for feat, candidate in peer_raw.items():
        combo = 0.85 * incumbent + 0.10 * context + 0.05 * candidate
        combos[f"inc85_ctx10_{feat}05"] = select(labels, guard, incumbent, combo, 1.0, fold_ids)
        combo = 0.80 * incumbent + 0.10 * context + 0.10 * candidate
        combos[f"inc80_ctx10_{feat}10"] = select(labels, guard, incumbent, combo, 1.0, fold_ids)
    candidate_scores = {
        "incumbent": incumbent,
        "inc85_ctx10_neighbor_residual05": 0.85 * incumbent + 0.10 * context + 0.05 * peer_raw["neighbor_residual"],
        "inc80_ctx10_neighbor_residual10": 0.80 * incumbent + 0.10 * context + 0.10 * peer_raw["neighbor_residual"],
    }
    # Match hot_peak to the existing thermal-shape evaluator for direct AP
    # comparisons with the deployed candidate's OOF recipe.
    peak_chunks = []
    for f in ("0", "1", "2"):
        m = np.isin(ids, foldmap[f])
        vals = []
        for start in range(0, int(m.sum()), 512):
            g = np.asarray(X[m, 2, 4:-4, 4:-4][start:start+512], dtype=np.float32)
            q50, q995 = np.quantile(g, [0.5, 0.995], axis=(1, 2))
            vals.append((q995 - q50) / (g.std(axis=(1, 2)) + 1e-5))
        peak_chunks.append(rank01(np.concatenate(vals)))
    hot_peak_rank = np.concatenate(peak_chunks)
    candidate_scores["inc80_ctx10_hot_peak10"] = 0.80 * incumbent + 0.10 * context + 0.10 * hot_peak_rank
    ap_rows = {}
    for name, score in candidate_scores.items():
        ap_rows[name] = {str(fi): ap_score(labels[fold_ids == fi], score[fold_ids == fi]) for fi in range(3)}
    result = {
        "method": "label-free same-image nearest-panel thermal contrast from synthetic-color OOF crops",
        "n": int(len(labels)), "positives": int(labels.sum()), "baseline_incumbent": baseline,
        "single_feature_residual_sweep": rows, "context_peer_combinations": combos,
        "fold_ap": ap_rows,
        "features": "per-panel hot-tail peak q99.5 minus median over std, compared against up to 8 nearest same-image panels using panel-centroid distance scaled by panel short side",
        "limitations": "three held-out acquisition folds; pooled fixed-quota proxy only, not leaderboard evidence; feature weights are diagnostic sweeps",
    }
    out = RESULTS / "pv_thermal_peer_oof.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS / "pv_thermal_peer_oof_ranks.npz",
                        neighbor_residual=peer_raw["neighbor_residual"],
                        neighbor_robust_z=peer_raw["neighbor_robust_z"],
                        neighbor_percentile=peer_raw["neighbor_percentile"],
                        hot_peak=hot_peak_rank)
    print(json.dumps({"baseline": baseline, "single_feature_residual_sweep": rows, "context_peer_combinations": combos, "saved": str(out)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
