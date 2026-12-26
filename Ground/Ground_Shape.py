"""Shape-based ground features (the definitions GroundV3.cpp uses; Ground_V3_Fit.py fits with them).  Everything is exact on rectangles:

For one piece C of a net on layer L (rectangles of that net on L that touch or overlap; or the whole net on L),
h = height of L above the substrate top, s = min spacing of L:
  A, P, K     area, outline length and number of convex corners of the union of C
  F           union of C's rectangles each grown by h on all four sides (square growth)
  rs          area(other same-layer metal in F, outside C) / area(F minus C)
  rb, ra      area(metal on ALL lower layers in F) / area(F),  area(metal on the layer just above in F) / area(F)
  gap         mean over C's outline of the distance to the nearest other same-layer rectangle, capped at h,
              in units of s (outline sampled at <= DS um steps, midpoints, length-weighted)
"Other metal" = every rectangle not in C (other nets, other pieces of the same net) plus, with mirroring, the
8 mirror copies of the whole window (all nets, C included) across its edges and corners.
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import numpy as np

DS = 0.02


def union_grid(rects, xs=None, ys=None):
    """compressed grid: xs, ys and a boolean matrix inside[i, j] for cell [xs[i], xs[i+1]] x [ys[j], ys[j+1]]"""
    if xs is None:
        xs = np.unique([r[0] for r in rects] + [r[2] for r in rects])
        ys = np.unique([r[1] for r in rects] + [r[3] for r in rects])
    cnt = np.zeros((len(xs) + 1, len(ys) + 1), np.int32)
    for r in rects:
        i1, i2 = np.searchsorted(xs, r[0]), np.searchsorted(xs, r[2])
        j1, j2 = np.searchsorted(ys, r[1]), np.searchsorted(ys, r[3])
        cnt[i1, j1] += 1; cnt[i2, j1] -= 1; cnt[i1, j2] -= 1; cnt[i2, j2] += 1
    inside = np.cumsum(np.cumsum(cnt, 0), 1)[:len(xs) - 1, :len(ys) - 1] > 0
    return xs, ys, inside


def cover_on(xs, ys, rects):
    """boolean coverage of the given compressed grid cells by rects (rect edges must be grid lines or outside)"""
    cnt = np.zeros((len(xs) + 1, len(ys) + 1), np.int32)
    for r in rects:
        x1, y1, x2, y2 = max(r[0], xs[0]), max(r[1], ys[0]), min(r[2], xs[-1]), min(r[3], ys[-1])
        if x2 <= x1 or y2 <= y1:
            continue
        i1, i2 = np.searchsorted(xs, x1), np.searchsorted(xs, x2)
        j1, j2 = np.searchsorted(ys, y1), np.searchsorted(ys, y2)
        cnt[i1, j1] += 1; cnt[i2, j1] -= 1; cnt[i1, j2] -= 1; cnt[i2, j2] += 1
    return np.cumsum(np.cumsum(cnt, 0), 1)[:len(xs) - 1, :len(ys) - 1] > 0


def clip(rects, box):
    out = []
    for r in rects:
        x1, y1, x2, y2 = max(r[0], box[0]), max(r[1], box[1]), min(r[2], box[2]), min(r[3], box[3])
        if x2 > x1 and y2 > y1:
            out.append((x1, y1, x2, y2))
    return out


def outline(rects):
    """area, outline segments [(x1, y1, x2, y2)], convex corners of the union"""
    xs, ys, ins = union_grid(rects)
    dx, dy = np.diff(xs), np.diff(ys)
    A = float((ins * np.outer(dx, dy)).sum())
    p = np.pad(ins, 1)
    segs = []
    # vertical boundary lines x = xs[i]: between cell column i-1 and i
    vb = p[:-1, 1:-1] != p[1:, 1:-1]                # shape (nx, ny-1): line i, cell row j
    for i, j in zip(*np.nonzero(vb)):
        segs.append((xs[i], ys[j], xs[i], ys[j + 1]))
    hb = p[1:-1, :-1] != p[1:-1, 1:]
    for i, j in zip(*np.nonzero(hb)):
        segs.append((xs[i], ys[j], xs[i + 1], ys[j]))
    q = p.astype(np.int8)
    s4 = q[:-1, :-1] + q[1:, :-1] + q[:-1, 1:] + q[1:, 1:]
    K = int((s4 == 1).sum())
    return A, segs, K


def dist_point_rects(px, py, R):
    """distance from points (arrays) to the nearest rectangle of R (array n x 4)"""
    if len(R) == 0:
        return np.full(len(px), np.inf)
    dx = np.maximum(np.maximum(R[None, :, 0] - px[:, None], 0), px[:, None] - R[None, :, 2])
    dy = np.maximum(np.maximum(R[None, :, 1] - py[:, None], 0), py[:, None] - R[None, :, 3])
    return np.sqrt(dx * dx + dy * dy).min(1)


def features(C, others, below, above, h, s):
    """C: rectangles of the piece; others: other same-layer rectangles; below: rectangles on all lower layers;
    above: rectangles on the layer just above.  Returns dict with A, P, K, rs, rb, ra, gap."""
    A, segs, K = outline(C)
    P = float(sum(abs(a[2] - a[0]) + abs(a[3] - a[1]) for a in segs))
    G = [(r[0] - h, r[1] - h, r[2] + h, r[3] + h) for r in C]
    bb = (min(r[0] for r in G), min(r[1] for r in G), max(r[2] for r in G), max(r[3] for r in G))
    oth, bel, abv = clip(others, bb), clip(below, bb), clip(above, bb)
    allr = G + C + oth + bel + abv
    xs = np.unique([r[0] for r in allr] + [r[2] for r in allr])
    ys = np.unique([r[1] for r in allr] + [r[3] for r in allr])
    cell = np.outer(np.diff(xs), np.diff(ys))
    f = cover_on(xs, ys, G)
    c = cover_on(xs, ys, C)
    aF = (cell * f).sum()
    ring = f & ~c
    aR = (cell * ring).sum()
    rs = (cell * (ring & cover_on(xs, ys, oth))).sum() / aR if aR > 0 and oth else 0.0
    rb = (cell * (f & cover_on(xs, ys, bel))).sum() / aF if bel else 0.0
    ra = (cell * (f & cover_on(xs, ys, abv))).sum() / aF if abv else 0.0
    # gap along the outline
    R = np.array([r for r in clip(others, bb)], float).reshape(-1, 4)
    px, py, wt = [], [], []
    for a in segs:
        L = abs(a[2] - a[0]) + abs(a[3] - a[1])
        n = max(1, int(np.ceil(L / DS - 1e-9)))
        t = (np.arange(n) + 0.5) / n
        px += list(a[0] + (a[2] - a[0]) * t); py += list(a[1] + (a[3] - a[1]) * t); wt += [L / n] * n
    px, py, wt = np.array(px), np.array(py), np.array(wt)
    d = np.minimum(dist_point_rects(px, py, R), h)
    gap = float((d * wt).sum() / wt.sum()) / s
    return dict(A=A, P=P, K=K, rs=float(rs), rb=float(rb), ra=float(ra), gap=gap)


def components(rects):
    """split rectangles into touching/overlapping groups"""
    n = len(rects); par = list(range(n))
    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            a, b = rects[i], rects[j]
            if a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]:
                par[f(i)] = f(j)
    g = {}
    for i in range(n):
        g.setdefault(f(i), []).append(rects[i])
    return list(g.values())


def mirror_copies(rects, win):
    """the 8 mirror images of the window's rectangles across its edges and corners"""
    x1, y1, x2, y2 = win
    out = []
    for mx in (-1, 0, 1):
        for my in (-1, 0, 1):
            if mx == 0 and my == 0:
                continue
            for r in rects:
                a, b, c, d = r
                if mx == -1: a, c = 2 * x1 - c, 2 * x1 - a
                if mx == 1: a, c = 2 * x2 - c, 2 * x2 - a
                if my == -1: b, d = 2 * y1 - d, 2 * y1 - b
                if my == 1: b, d = 2 * y2 - d, 2 * y2 - b
                out.append((a, b, c, d))
    return out