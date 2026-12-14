"""Register overlapping frames of one continuous shoot and link the same physical module across frames.

register_set(images)  -> verified pairwise homographies (SIFT + ratio test + RANSAC + photometric NCC check)
link_polygons(...)    -> (frame_a, idx_a, frame_b, idx_b, iou) links between polygons after warping a->b
Frames are 640x512 IR images whose background outside the annotated modules is black (dataset README),
so features come from the module arrays only.
"""
import itertools
import numpy as np
import cv2
from shapely.geometry import Polygon

SIFT = cv2.SIFT_create(nfeatures=1500)


def gray_of(img_bgr):
    if img_bgr.ndim == 2:
        return img_bgr
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def features(img_bgr):
    g = gray_of(img_bgr)
    fg = (img_bgr.max(2) if img_bgr.ndim == 3 else img_bgr) > 20
    mask = cv2.dilate(fg.astype(np.uint8), np.ones((5, 5), np.uint8))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    kp, des = SIFT.detectAndCompute(clahe, mask)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    return {"pts": pts, "des": des, "gray": g.astype(np.float32), "fg": fg}


_BF = cv2.BFMatcher(cv2.NORM_L2)


def match_pair(fa, fb, ratio=0.75, min_inliers=30, min_ratio=0.3, min_ncc=0.85, min_overlap=0.15):
    """Homography mapping frame a -> frame b, or None if not verified."""
    if fa["des"] is None or fb["des"] is None or len(fa["pts"]) < 20 or len(fb["pts"]) < 20:
        return None
    knn = _BF.knnMatch(fa["des"], fb["des"], k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < min_inliers:
        return None
    src = fa["pts"][[m.queryIdx for m in good]]
    dst = fb["pts"][[m.trainIdx for m in good]]
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0, maxIters=3000, confidence=0.999)
    if H is None:
        return None
    n_in = int(inl.sum())
    if n_in < min_inliers or n_in / len(good) < min_ratio:
        return None
    # reject degenerate warps (strong perspective / flips / big scale change)
    det = np.linalg.det(H[:2, :2])
    if not (0.5 < det < 2.0) or abs(H[2, 0]) > 2e-3 or abs(H[2, 1]) > 2e-3:
        return None
    h, w = fb["gray"].shape
    wa = cv2.warpPerspective(fa["gray"], H, (w, h), flags=cv2.INTER_LINEAR)
    wfg = cv2.warpPerspective(fa["fg"].astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST).astype(bool)
    both = wfg & fb["fg"]
    if both.sum() < min_overlap * max(fb["fg"].sum(), 1):
        return None
    x, y = wa[both], fb["gray"][both]
    x, y = x - x.mean(), y - y.mean()
    ncc = float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-6))
    if ncc < min_ncc:
        return None
    return {"H": H, "inliers": n_in, "ncc": ncc, "overlap": float(both.sum() / max(fb["fg"].sum(), 1))}


def register_set(names, feats, log_every=0):
    pairs = {}
    combos = list(itertools.combinations(range(len(names)), 2))
    for t, (i, j) in enumerate(combos):
        r = match_pair(feats[i], feats[j])
        if r is not None:
            pairs[(names[i], names[j])] = r
        if log_every and t % log_every == 0:
            print(f"   pair {t}/{len(combos)}  verified {len(pairs)}", flush=True)
    return pairs


def warp_poly(points, H):
    p = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)


def _poly(pts):
    p = Polygon(pts)
    return p if p.is_valid else p.buffer(0)


def link_polygons(pairs, polys, min_iou=0.5, img_shape=(512, 640)):
    """polys: {frame: [points,...]}.  For each verified pair, warp a's polygons into b and keep one-to-one
    matches with IoU >= min_iou whose warped polygon lies inside b's image."""
    h, w = img_shape
    frame_box = Polygon([(0, 0), (w, 0), (w, h), (0, h)])
    links = []
    for (a, b), r in pairs.items():
        PA = [_poly(warp_poly(p, r["H"])) for p in polys[a]]
        PB = [_poly(p) for p in polys[b]]
        cand = []
        for i, pa in enumerate(PA):
            if pa.area <= 0 or pa.intersection(frame_box).area < 0.9 * pa.area:
                continue                                    # module leaves frame b -> not comparable
            for j, pb in enumerate(PB):
                if not pa.intersects(pb):
                    continue
                inter = pa.intersection(pb).area
                iou = inter / (pa.area + pb.area - inter)
                if iou >= min_iou:
                    cand.append((iou, i, j))
        used_a, used_b = set(), set()
        for iou, i, j in sorted(cand, reverse=True):
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            links.append((a, i, b, j, iou))
    return links


def components(links, nodes):
    """Union-find over (frame, idx) nodes -> {node: component id}."""
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, i, b, j, _ in links:
        ra, rb = find((a, i)), find((b, j))
        if ra != rb:
            parent[ra] = rb
    return {n: find(n) for n in nodes}
