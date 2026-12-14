"""Official F1_TIoU (author-kit README section 5), copied from C:\\AICUP_太陽面板\\work\\official_metric.py
so that nothing is imported from (or written into) the read-only source folder."""
from shapely.geometry import Polygon
from shapely.ops import unary_union


def to_poly(points):
    if len(points) == 2:
        (x1, y1), (x2, y2) = points
        points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    p = Polygon(points)
    if not p.is_valid:
        p = p.buffer(0)
    return p


def _iou(a, b, inter):
    u = a.area + b.area - inter
    return inter / u if u > 0 else 0.0


def tiou_image(preds, gts):
    """Returns (sum r(g), sum s(p)) for one image and one class."""
    if not preds or not gts:
        return 0.0, 0.0
    I = [[(p.intersection(g).area if p.area > 0 and g.area > 0 and p.intersects(g) else 0.0) for g in gts]
         for p in preds]
    r_sum = 0.0
    for j, g in enumerate(gts):
        best_i, best = -1, 0.0
        for i in range(len(preds)):
            if I[i][j] > best:
                best, best_i = I[i][j], i
        if best_i >= 0 and g.area > 0:
            r_sum += _iou(preds[best_i], g, best) * (best / g.area)
    s, assigned = [], []
    for i, p in enumerate(preds):
        best_j, best = -1, 0.0
        for j in range(len(gts)):
            if I[i][j] > best:
                best, best_j = I[i][j], j
        if best_j < 0:
            s.append(0.0)
            assigned.append(-1)
            continue
        others = [gts[j] for j in range(len(gts)) if j != best_j and I[i][j] > 0]
        o = 0.0
        if others:
            o = p.intersection(unary_union(others)).difference(gts[best_j]).area / p.area
        s.append(_iou(p, gts[best_j], best) * (1 - o))
        assigned.append(best_j)
    keep = {}
    for i, j in enumerate(assigned):
        if j >= 0 and (j not in keep or s[i] > s[keep[j]]):
            keep[j] = i
    return r_sum, sum(s[i] for i in keep.values())


def f1_single_class(pred_polys, gt_polys):
    """pred_polys / gt_polys: {key: [points, ...]} for ONE class.  Returns (F1, R, P, nP, nG)."""
    R = S = nG = nP = 0
    for k in set(gt_polys) | set(pred_polys):
        P = [to_poly(x) for x in pred_polys.get(k, [])]
        G = [to_poly(x) for x in gt_polys.get(k, [])]
        nP += len(P)
        nG += len(G)
        r, s = tiou_image(P, G)
        R += r
        S += s
    Rc = R / nG if nG else 0.0
    Pc = S / nP if nP else 0.0
    f1 = 2 * Rc * Pc / (Rc + Pc) if Rc + Pc > 0 else 0.0
    return f1, Rc, Pc, nP, nG
