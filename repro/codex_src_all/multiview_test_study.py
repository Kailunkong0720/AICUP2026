"""Register the colour test IR frames, link the submitted module polygons across frames and measure how
consistent the current hotspot selection is inside each physical-module track.

Writes cache/multiview_test_color.pkl (pairs, links, components) for the candidate builder.
"""
import json, os, pickle, sys, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiview_register import features, register_set, link_polygons, components

SRC = __import__("codex_paths").AICUP
BASE = __import__("os").path.join(__import__("codex_paths").AICUP, "submission_TC_fg_eo0.5_irc0.5_ird1_col0.5t_gadq.json")
OUT = __import__("os").path.join(__import__("codex_paths").CODEX, "cache", "multiview_test_color.pkl")


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def is_color(im):
    sm = im[::4, ::4].astype(int)
    return np.abs(sm[..., 0] - sm[..., 1]).mean() + np.abs(sm[..., 1] - sm[..., 2]).mean() > 6


def main():
    t0 = time.time()
    sub = json.load(open(BASE, encoding="utf-8"))
    names, feats, polys, labels = [], [], {}, {}
    for key in sorted(k for k in sub if "/IR/" in k):
        img = imread(os.path.join(SRC, "9_30_test_set", key.replace("/", os.sep)))
        if not is_color(img):
            continue
        names.append(key)
        feats.append(features(img))
        polys[key] = [o["points"] for o in sub[key]]
        labels[key] = [int(o["label"] == "hotspot") for o in sub[key]]
    print("colour frames", len(names), flush=True)
    pairs = register_set(names, feats, log_every=4000)
    links = link_polygons(pairs, polys)
    nodes = [(n, k) for n in names for k in range(len(polys[n]))]
    comp = components(links, nodes)
    pickle.dump({"names": names, "pairs": {k: {kk: (vv.tolist() if hasattr(vv, "tolist") else vv) for kk, vv in v.items()}
                                           for k, v in pairs.items()}, "links": links, "comp": comp},
                open(OUT, "wb"))
    linked = {(a, i) for a, i, *_ in links} | {(b, j) for _, _, b, j, _ in links}
    tracks = {}
    for (n, k), c in comp.items():
        tracks.setdefault(c, []).append(labels[n][k])
    multi = [v for v in tracks.values() if len(v) > 1]
    pos_multi = [v for v in multi if sum(v) > 0]
    mixed = [v for v in pos_multi if sum(v) < len(v)]
    n_hot_in_mixed = sum(sum(v) for v in mixed)
    print(f"verified pairs {len(pairs)}, links {len(links)}, modules {len(nodes)}, with another view {len(linked) / len(nodes):.1%}, "
          f"physical tracks {len(tracks)} (multi-view {len(multi)}, median size {np.median([len(v) for v in multi]) if multi else 0})")
    print(f"current hotspots {sum(sum(v) for v in labels.values())}; multi-view tracks containing a hotspot {len(pos_multi)}; "
          f"of these MIXED (hotspot in some views only) {len(mixed)}, holding {n_hot_in_mixed} hotspot labels; "
          f"[{time.time() - t0:.0f}s]")
    sizes = np.array([len(v) for v in mixed])
    frac = np.array([sum(v) / len(v) for v in mixed])
    if len(mixed):
        print("mixed tracks: size quantiles", np.percentile(sizes, [25, 50, 75, 90]).round(1),
              "| hotspot share quantiles", np.percentile(frac, [10, 25, 50, 75, 90]).round(2))


if __name__ == "__main__":
    main()
