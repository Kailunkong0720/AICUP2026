"""Training-side study of multi-view consistency (no test data, no training of models).

Per source group: register all frame pairs, link GT module polygons across frames, then report
  * how many modules have another view, track sizes
  * GT label consistency across views (is a hotspot labelled hotspot in every frame?)
Results feed the decision whether score aggregation across views can be valid.
usage: python multiview_train_study.py G02 G04 ...
"""
import csv, json, os, pickle, sys, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiview_register import features, register_set, link_polygons, components

SRC = __import__("codex_paths").AICUP
OUT = __import__("os").path.join(__import__("codex_paths").CODEX, "cache", "multiview_train")


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(SRC, "SolarDefectDataset_supplement", "train_groups.csv"), encoding="utf-8") as f:
        group = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    for g in sys.argv[1:]:
        t0 = time.time()
        names = sorted(i for i, gg in group.items() if gg == g)
        feats, polys, labels = [], {}, {}
        for n in names:
            feats.append(features(imread(os.path.join(SRC, r"9_16_train_set\train\IR\image", n + ".jpg"))))
            shapes = [s for s in json.load(open(os.path.join(SRC, r"9_16_train_set\train\IR\label", n + ".json"),
                                                encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
            polys[n] = [s["points"] for s in shapes]
            labels[n] = [int(s["label"] == "hotspot") for s in shapes]
        pairs = register_set(names, feats, log_every=5000)
        links = link_polygons(pairs, polys)
        nodes = [(n, k) for n in names for k in range(len(polys[n]))]
        comp = components(links, nodes)
        pickle.dump({"names": names, "pairs": {k: {kk: (vv.tolist() if hasattr(vv, "tolist") else vv) for kk, vv in v.items()}
                                               for k, v in pairs.items()},
                     "links": links, "comp": comp}, open(os.path.join(OUT, f"{g}.pkl"), "wb"))
        # statistics
        linked = {(a, i) for a, i, b, j, _ in links} | {(b, j) for a, i, b, j, _ in links}
        sizes = {}
        for n, c in comp.items():
            sizes[c] = sizes.get(c, 0) + 1
        agree = [labels[a][i] == labels[b][j] for a, i, b, j, _ in links]
        pos_links = [(labels[a][i], labels[b][j]) for a, i, b, j, _ in links if labels[a][i] or labels[b][j]]
        both_pos = sum(1 for x, y in pos_links if x and y)
        n_pos = sum(sum(v) for v in labels.values())
        # per positive track: share of its views labelled hotspot
        track_lab = {}
        for (n, k), c in comp.items():
            track_lab.setdefault(c, []).append(labels[n][k])
        mixed = [v for v in track_lab.values() if len(v) > 1 and 0 < sum(v) < len(v)]
        pos_tracks = [v for v in track_lab.values() if sum(v) > 0 and len(v) > 1]
        print(f"{g}: frames {len(names)}, modules {len(nodes)} (hotspot {n_pos}), verified pairs {len(pairs)}, "
              f"links {len(links)}, modules with another view {len(linked) / max(len(nodes), 1):.1%}, "
              f"median track size (multi-view) {np.median([s for s in sizes.values() if s > 1]) if any(s > 1 for s in sizes.values()) else 0}  "
              f"[{time.time() - t0:.0f}s]")
        print(f"   label agreement over links {np.mean(agree) if agree else float('nan'):.4f}; "
              f"links touching a hotspot {len(pos_links)}, both hotspot {both_pos} "
              f"({both_pos / max(len(pos_links), 1):.1%}); multi-view tracks with mixed labels {len(mixed)} of "
              f"{len(pos_tracks)} positive multi-view tracks", flush=True)


if __name__ == "__main__":
    main()
