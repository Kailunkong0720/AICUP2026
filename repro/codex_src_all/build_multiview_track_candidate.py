"""Track-consistent colour-IR hotspot selection (multi-view), built on the user's best file.

Per-view score: combined_rank of the alpha-25.7 policy (Codex's saved test rows, 16,336 colour panels).
Tracks: physical modules linked across registered colour frames (multiview_test_study.py).
Rule (pre-declared, validated on group-held-out OOF: 413 -> 444 of 444 positives at the same quota):
track score = mean of its scored views; rank tracks; select whole tracks until the colour hotspot count
reaches the current count (900), choosing the stopping point closest to 900.
Only colour IR labels change; geometry, EO, grey IR are untouched.  New hotspots get the pipeline's
reason rule (EO crack in the paired image -> break sentence, else micro-crack sentence).
"""
import collections, hashlib, json, os, pickle, sys
import numpy as np

BASE = __import__("os").path.join(__import__("codex_paths").AICUP, "submission_TC_fg_eo0.5_irc0.5_ird1_col0.5t_gadq.json")
ROWS = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "preds_test_pv_pairwise_bceckpt_a0257_top17swaps_protected790_pool1400.json")
TRACKS = __import__("os").path.join(__import__("codex_paths").CODEX, "cache", "multiview_test_color.pkl")
OUT = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "submission_TC_fg_multiview_trackmean.json")
HOT_BREAK = "推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。"
HOT_MICRO = "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。"


def main():
    base = json.load(open(BASE, encoding="utf-8"))
    rows = json.load(open(ROWS, encoding="utf-8"))
    tr = pickle.load(open(TRACKS, "rb"))
    comp, names = tr["comp"], tr["names"]
    score = {(r["image"], int(r["base_object_index"])): float(r["combined_rank"]) for r in rows}
    nodes = [(n, k) for n in names for k in range(len(base[n]))]
    assert all(k in comp for k in nodes), "track file does not cover the base colour polygons"
    # base must still have the same colour polygons as when the tracks were built
    cur = {(n, k): base[n][k]["label"] == "hotspot" for n, k in nodes}
    n_cur = sum(cur.values())
    tracks = collections.defaultdict(list)
    for nd in nodes:
        tracks[comp[nd]].append(nd)
    tscore = {}
    unscored = 0
    for t, members in tracks.items():
        s = [score[m] for m in members if m in score]
        unscored += len(members) - len(s)
        tscore[t] = float(np.mean(s)) if s else -1.0
    order = sorted(tracks, key=lambda t: (-tscore[t], -len(tracks[t])))
    chosen, total = [], 0
    for t in order:
        size = len(tracks[t])
        if total + size > n_cur and abs(total + size - n_cur) >= abs(total - n_cur):
            break
        chosen.append(t)
        total += size
    new = {nd: False for nd in nodes}
    for t in chosen:
        for m in tracks[t]:
            new[m] = True
    out = json.loads(json.dumps(base))
    added = removed = 0
    for (n, k) in nodes:
        o = out[n][k]
        if new[(n, k)] and o["label"] != "hotspot":
            eo_crack = any(x["label"] == "crack" for x in out[n.replace("/IR/", "/EO/")])
            o["label"] = "hotspot"
            o["reason"] = HOT_BREAK if eo_crack else HOT_MICRO
            added += 1
        elif not new[(n, k)] and o["label"] == "hotspot":
            o["label"] = "solar_panel"
            o.pop("reason", None)
            removed += 1
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    # consistency diagnostics
    multi = [t for t in tracks if len(tracks[t]) > 1]
    mixed_before = sum(1 for t in multi if 0 < sum(cur[m] for m in tracks[t]) < len(tracks[t]))
    mixed_after = sum(1 for t in multi if 0 < sum(new[m] for m in tracks[t]) < len(tracks[t]))
    cur_tracks = {comp[m] for m in nodes if cur[m]}
    summary = {"base": BASE, "output": OUT, "sha256": hashlib.sha256(open(OUT, "rb").read()).hexdigest(),
               "colour_modules": len(nodes), "unscored_views": unscored, "tracks": len(tracks),
               "colour_hotspots_before": n_cur, "colour_hotspots_after": total,
               "tracks_selected_before": len(cur_tracks), "tracks_selected_after": len(chosen),
               "kept_tracks": len(cur_tracks & set(chosen)),
               "labels_added": added, "labels_removed": removed,
               "mixed_tracks_before": mixed_before, "mixed_tracks_after": mixed_after,
               "total_hotspots": sum(o["label"] == "hotspot" for v in out.values() for o in v)}
    json.dump(summary, open(OUT.replace("submission_", "build_").replace(".json", "_summary.json"), "w"), indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
