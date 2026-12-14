"""Registration sanity check: for some colour tracks whose selection changed, show every view's crop
side by side (green = was hotspot in the base, red = was not)."""
import collections, json, os, pickle
import numpy as np
import cv2

SRC = __import__("codex_paths").AICUP
BASE = __import__("os").path.join(__import__("codex_paths").AICUP, "submission_TC_fg_eo0.5_irc0.5_ird1_col0.5t_gadq.json")
NEW = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "submission_TC_fg_multiview_trackmean.json")
TR = __import__("os").path.join(__import__("codex_paths").CODEX, "cache", "multiview_test_color.pkl")
OUT = __import__("os").path.join(__import__("codex_paths").CODEX, "results", "multiview_tracks_check.jpg")


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


base = json.load(open(BASE, encoding="utf-8"))
new = json.load(open(NEW, encoding="utf-8"))
tr = pickle.load(open(TR, "rb"))
tracks = collections.defaultdict(list)
for nd, c in tr["comp"].items():
    tracks[c].append(nd)
completed, dropped = [], []
for t, m in tracks.items():
    b = sum(base[n][k]["label"] == "hotspot" for n, k in m)
    a = sum(new[n][k]["label"] == "hotspot" for n, k in m)
    if 0 < b < len(m) and a == len(m):
        completed.append(t)
    elif 0 < b < len(m) and a == 0:
        dropped.append(t)
rng = np.random.default_rng(0)
pick = [("completed", completed[i]) for i in rng.choice(len(completed), min(4, len(completed)), replace=False)] + \
       [("dropped", dropped[i]) for i in rng.choice(len(dropped), min(4, len(dropped)), replace=False)]
rows, cache = [], {}
for kind, t in pick:
    tiles = []
    for n, k in sorted(tracks[t])[:10]:
        if n not in cache:
            cache[n] = imread(os.path.join(SRC, "9_30_test_set", n.replace("/", os.sep)))
        img = cache[n]
        pts = np.asarray(base[n][k]["points"], np.float32)
        x0, y0 = np.floor(pts.min(0)).astype(int) - 12
        x1, y1 = np.ceil(pts.max(0)).astype(int) + 12
        x0, y0 = max(x0, 0), max(y0, 0)
        c = img[y0:y1, x0:x1].copy()
        col = (0, 255, 0) if base[n][k]["label"] == "hotspot" else (0, 0, 255)
        cv2.polylines(c, [np.round(pts - [x0, y0]).astype(np.int32)], True, col, 1)
        tiles.append(cv2.resize(c, (96, 132), interpolation=cv2.INTER_NEAREST))
    tiles += [np.zeros((132, 96, 3), np.uint8)] * (10 - len(tiles))
    row = np.hstack(tiles)
    cv2.putText(row, kind, (2, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    rows.append(row)
cv2.imwrite(OUT, np.vstack(rows))
print(len(completed), "completed tracks,", len(dropped), "dropped tracks ->", OUT)
