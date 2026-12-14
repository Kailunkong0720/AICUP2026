"""Foreground-guided polygon refinement for AICUP PV panels.

The organizers blacked out everything outside the annotated modules (training: foreground vs GT
union IoU 0.988 IR / 0.993 EO).  Given predicted module polygons for one image, each foreground pixel
is assigned to the predicted polygon that contains it (highest-confidence polygon wins overlaps), or
to the nearest polygon within `reach` px.  A polygon's refined shape is the outline of the
foreground pixels it owns, so edges that border the black background snap to the true module
boundary while edges shared with neighbouring modules stay where the prediction put them.
"""
import numpy as np
import cv2
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union


def foreground(img_bgr, thr):
    """Non-black pixels.  Uses the brightest channel so dark-blue EO modules and palette colours count."""
    fg = img_bgr.max(2) > thr
    # remove isolated JPEG specks
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    return fg


def _rasterize(polys, order, shape):
    lab = np.zeros(shape, np.int32)                      # 0 = none, i+1 = polygon i
    for i in order:                                      # later polygons overwrite earlier ones
        pts = np.round(np.asarray(polys[i], np.float32) * 4).astype(np.int32)   # 2-bit sub-pixel
        cv2.fillPoly(lab, [pts], int(i) + 1, shift=2)
    return lab


def _rasterize_nearest(polys, shape):
    """Label map where a pixel covered by several polygons goes to the polygon whose centroid is
    closest (distance scaled by sqrt(area)); needs no confidences."""
    h, w = shape
    lab = np.zeros(shape, np.int32)
    best = np.full(shape, np.inf, np.float32)
    for i, pl in enumerate(polys):
        pts = np.asarray(pl, np.float32)
        if len(pts) < 3:
            continue
        P = Polygon(pts)
        if P.area <= 0:
            continue
        x0, y0 = np.floor(pts.min(0)).astype(int)
        x1, y1 = np.ceil(pts.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1 + 1, w), min(y1 + 1, h)
        if x1 <= x0 or y1 <= y0:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round((pts - [x0, y0]) * 4).astype(np.int32)], 1, shift=2)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = (np.hypot(xx - P.centroid.x, yy - P.centroid.y) / np.sqrt(P.area)).astype(np.float32)
        sub_best, sub_lab = best[y0:y1, x0:x1], lab[y0:y1, x0:x1]
        sel = m.astype(bool) & (d < sub_best)
        sub_best[sel] = d[sel]
        sub_lab[sel] = i + 1
    return lab


def _fit_quad(contour):
    """Quadrilateral from a contour: 4 corners from approxPolyDP on the hull, then each side refit by
    least squares to the contour points nearest to it, corners = intersections of adjacent lines."""
    hull = cv2.convexHull(contour.astype(np.float32))
    peri = cv2.arcLength(hull, True)
    approx = None
    for eps in np.linspace(0.01, 0.15, 29):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            approx = a.reshape(-1, 2).astype(np.float64)
            break
        if len(a) < 4:
            break
    if approx is None:
        return None
    pts = contour.reshape(-1, 2).astype(np.float64)
    lines = []
    for k in range(4):
        p, q = approx[k], approx[(k + 1) % 4]
        d = q - p
        L = np.linalg.norm(d)
        if L < 1e-6:
            return None
        n = np.array([-d[1], d[0]]) / L
        t = (pts - p) @ (d / L)
        dist = np.abs((pts - p) @ n)
        sel = (t > 0.1 * L) & (t < 0.9 * L) & (dist < max(2.0, 0.05 * L))
        if sel.sum() < 3:
            lines.append((p, d / L))
            continue
        P = pts[sel]
        c = P.mean(0)
        _, _, vt = np.linalg.svd(P - c)
        lines.append((c, vt[0]))
    corners = []
    for k in range(4):
        (c1, d1), (c2, d2) = lines[k - 1], lines[k]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return None
        s = np.linalg.solve(A, c2 - c1)
        corners.append(c1 + s[0] * d1)
    corners = np.array(corners)
    # reject wild intersections (nearly parallel neighbours)
    if np.abs(corners - approx).max() > 0.25 * np.sqrt(cv2.contourArea(approx.astype(np.float32)) + 1):
        return None
    return corners


def _region_polygon(mask, max_pts=100, shape="hull", pad=0.5):
    """Outline of a binary mask as a polygon in pixel-edge coordinates (largest component)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 1:
        return None
    if shape == "rect":
        hull = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float64)
    elif shape == "quad":
        q = _fit_quad(c)
        hull = q if q is not None else cv2.convexHull(c).reshape(-1, 2).astype(np.float64)
    else:
        hull = cv2.convexHull(c).reshape(-1, 2).astype(np.float64)
    # contour points are pixel centres; push the outline out by `pad` px to cover full pixels
    p = Polygon(hull)
    if pad:
        p = p.buffer(pad, join_style=2)
    if isinstance(p, MultiPolygon):
        p = max(p.geoms, key=lambda g: g.area)
    xy = np.asarray(p.exterior.coords)[:-1]
    approx = cv2.approxPolyDP(xy.astype(np.float32).reshape(-1, 1, 2), 0.4, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = xy
    if len(approx) > max_pts:
        approx = approx[:: int(np.ceil(len(approx) / max_pts))]
    return [[round(float(x), 1), round(float(y), 1)] for x, y in approx]


def _trim(orig_pts, new_pts):
    """new ∩ original: only remove area, never add (keeps the original where new pokes out)."""
    a, b = Polygon(orig_pts), Polygon(new_pts)
    a, b = (a if a.is_valid else a.buffer(0)), (b if b.is_valid else b.buffer(0))
    p = a.intersection(b)
    if p.is_empty or p.area <= 0:
        return None
    if not isinstance(p, Polygon):
        p = max(getattr(p, "geoms", [p]), key=lambda g: g.area)
        if not isinstance(p, Polygon):
            return None
    xy = np.asarray(p.exterior.coords)[:-1]
    if len(xy) > 100:
        xy = xy[:: int(np.ceil(len(xy) / 100))]
    return [[round(float(x), 1), round(float(y), 1)] for x, y in xy]


def refine_image(img_bgr, polys, confs=None, thr=20, reach=6, mode="partition", min_keep=0.0,
                 shape="hull", pad=0.5, overlap="resolve", trim_only=False):
    out = _refine_image(img_bgr, polys, confs, thr, reach, mode, min_keep, shape, pad, overlap)
    if trim_only:
        out = [None if r is None else _trim(p, r) for p, r in zip(polys, out)]
    return out


def _refine_image(img_bgr, polys, confs=None, thr=20, reach=6, mode="partition", min_keep=0.0,
                  shape="hull", pad=0.5, overlap="resolve"):
    """Return refined polygons (same order; None = drop) for one image.

    mode='clip'      : polygon ∩ foreground (only trims, never extends)
    mode='partition' : foreground pixels within `reach` px of a polygon are assigned to it
    min_keep         : drop a polygon whose owned foreground area < min_keep × its own area
    """
    h, w = img_bgr.shape[:2]
    fg = foreground(img_bgr, thr)
    n = len(polys)
    if n == 0:
        return []
    if overlap == "nearest" or confs is None:
        lab = _rasterize_nearest(polys, (h, w))
    else:
        order = np.argsort(np.asarray(confs, float))     # low conf first -> high conf painted last
        lab = _rasterize(polys, order, (h, w))
    if mode == "partition" and reach > 0:
        inside = lab > 0
        # nearest labelled pixel for every unlabelled pixel
        dist, idx = cv2.distanceTransformWithLabels((~inside).astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(inside)
        pix_lab = np.zeros(idx.max() + 1, np.int32)
        pix_lab[idx[ys, xs]] = lab[ys, xs]
        near = pix_lab[idx]
        grow = (~inside) & fg & (dist <= reach)
        lab = np.where(grow, near, lab)
    out = []
    if overlap == "keep" and mode == "clip":
        # each polygon is clipped independently; overlaps between neighbours are kept
        for i in range(n):
            m = np.zeros((h, w), np.uint8)
            pts = np.round(np.asarray(polys[i], np.float32) * 4).astype(np.int32)
            cv2.fillPoly(m, [pts], 1, shift=2)
            m = m.astype(bool) & fg
            poly_area = Polygon(polys[i]).area if len(polys[i]) >= 3 else 0
            if m.sum() == 0 or (poly_area > 0 and m.sum() < min_keep * poly_area):
                out.append(None)
                continue
            out.append(_region_polygon(m, shape=shape, pad=pad))
        return out
    own = np.where(fg, lab, 0)
    areas = np.bincount(own.ravel(), minlength=n + 1)
    for i in range(n):
        poly_area = Polygon(polys[i]).area if len(polys[i]) >= 3 else 0
        if areas[i + 1] == 0 or (poly_area > 0 and areas[i + 1] < min_keep * poly_area):
            out.append(None)
            continue
        out.append(_region_polygon(own == i + 1, shape=shape, pad=pad))
    return out
