#!/usr/bin/env python3
"""Solve a CapBench CAP3D window in FastCap2 -- same conductors, same layered dielectric -- and compare with the
true values (RWCap SPEF) and Raphael.  Checks that our FastCap2 setup reproduces CapBench before tables are built
with it.

    python3 Fc_Cap3d.py W10 --dir capbench/small                 # one window
    python3 Fc_Cap3d.py W10,W100 --dir capbench/small --jobs 2   # several, in parallel (one core each)
    python3 Fc_Cap3d.py W10 --dir capbench/small --smoke         # coarse mesh: only to see the script runs
    python3 Fc_Cap3d.py --summary                                # compare everything solved so far
    options: --mesh 0.08 (conductor panel size, um)  --diel-mesh 0.3 (dielectric planes near the wires)
             --margin 1.0 (dielectric planes extend this far beyond the window)  --depth N (FastCap2 partitioning)
             --uniform 3.9 (ONE dielectric everywhere instead of the layers: to see how much the layers matter)

Geometry, as in the CAP3D file:
  - every <conductor> is one FastCap2 conductor (GROUND = the substrate plate; VDD / VSS; cell-internal Net.N; vias)
  - faces shared by two blocks of the same conductor (abutting / overlapping / via on metal) are removed, so no
    two panels of one conductor sit on top of each other; coplanar overlaps are emitted once
  - every face sits in exactly one dielectric (side faces are split where they cross a dielectric interface) and
    is given that dielectric's permittivity
  - one flat dielectric interface at each <plate_medium> z_top (except the topmost), covering the window plus
    --margin, with holes where conductors cut through or sit on it
Not like RWCap: FastCap2 has an open boundary, so beyond the window (+ margin) there is no dielectric layering and
no geometry.  Nets near the window edge are the most likely to differ for that reason.

Open question (first smoke run, W10, coarse mesh): three wires running the full window width came out 12-16% high
while the rest matched within a few %.  Not the dielectric margin (0.5 vs 2 um changed them by ~1%).  The fine-mesh
run decides whether it is the coarse mesh or something about how the window edge is treated.

Results go to Fc_Cap3d.jsonl (one line per window solve: settings, conductor names, the full matrix in fF).
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, json, os, re, sys, time
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Fc_Cap3d.jsonl")
EPS = 1e-7


# ---------------------------------------------------------------- CAP3D
def parse_cap3d(path):
    txt = open(path).read()
    win = re.search(r"<window>.*?v1\(([^)]*)\)\s*v2\(([^)]*)\)", txt, re.S)
    w1 = [float(x) for x in win.group(1).split(",")]
    w2 = [float(x) for x in win.group(2).split(",")]
    media = [(m.group(1), float(m.group(2)), float(m.group(3))) for m in
             re.finditer(r"<plate_medium>\s*name\s+(\S+)\s*diel\s+([\d.eE+-]+)\s*z_top\s+([\d.eE+-]+)", txt)]
    conds = {}
    for c in re.finditer(r"<conductor>\s*name\s+(\S+)(.*?)</conductor>", txt, re.S):
        boxes = []
        for b in re.finditer(r"basepoint\(([^)]*)\)\s*v1\(([^)]*)\)\s*v2\(([^)]*)\)\s*hvector\(([^)]*)\)", c.group(2)):
            bp, v1, v2, h = ([float(x) for x in b.group(k).split(",")] for k in (1, 2, 3, 4))
            if abs(v1[1]) + abs(v1[2]) + abs(v2[0]) + abs(v2[2]) + abs(h[0]) + abs(h[1]) > 1e-9:
                raise SystemExit(f"{path}: non axis-aligned block in {c.group(1)}")
            lo = [min(bp[0], bp[0] + v1[0]), min(bp[1], bp[1] + v2[1]), min(bp[2], bp[2] + h[2])]
            hi = [max(bp[0], bp[0] + v1[0]), max(bp[1], bp[1] + v2[1]), max(bp[2], bp[2] + h[2])]
            if all(hi[k] - lo[k] > 1e-9 for k in range(3)):
                boxes.append((lo, hi))
        conds.setdefault(c.group(1), []).extend(boxes)
    return (w1, w2), media, conds


# ---------------------------------------------------------------- 2D rectangle difference
def rect_minus(r, holes):
    """r = (u1, v1, u2, v2); holes = list of rects.  Returns r minus the union of holes, as rectangles
    (coordinate grid, then cells merged along u into strips)."""
    u1, v1, u2, v2 = r
    hs = [(max(a, u1), max(b, v1), min(c, u2), min(d, v2)) for a, b, c, d in holes]
    hs = [h for h in hs if h[2] - h[0] > EPS and h[3] - h[1] > EPS]
    if not hs:
        return [r]
    us = sorted({u1, u2, *[h[0] for h in hs], *[h[2] for h in hs]})
    vs = sorted({v1, v2, *[h[1] for h in hs], *[h[3] for h in hs]})
    out = []
    for j in range(len(vs) - 1):
        vm = (vs[j] + vs[j + 1]) / 2
        run = None
        for i in range(len(us) - 1):
            um = (us[i] + us[i + 1]) / 2
            covered = any(h[0] < um < h[2] and h[1] < vm < h[3] for h in hs)
            if not covered:
                run = (run[0], us[i + 1]) if run else (us[i], us[i + 1])
            elif run:
                out.append((run[0], vs[j], run[1], vs[j + 1])); run = None
        if run:
            out.append((run[0], vs[j], run[1], vs[j + 1]))
    return [o for o in out if o[2] - o[0] > EPS and o[3] - o[1] > EPS]


# ---------------------------------------------------------------- geometry -> faces
def medium_at(media, z):
    for name, eps, ztop in media:
        if z < ztop:
            return eps
    return media[-1][1]


def conductor_faces(boxes, iface_z):
    """exterior faces of one conductor: list of (axis, c, sign, (u1,v1,u2,v2), zrange-or-None)
    axis 0/1/2 = normal along x/y/z; (u, v) = the other two coordinates in order."""
    other = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
    emitted = {}
    faces = []
    boxes = [(b[0], b[1], b[2] if len(b) > 2 else None) for b in boxes]   # (lo, hi, panel size or None)
    for bi, (lo, hi, bmd) in enumerate(boxes):
        for ax in range(3):
            for sign, c in ((-1, lo[ax]), (+1, hi[ax])):
                ua, va = other[ax]
                r = (lo[ua], lo[va], hi[ua], hi[va])
                outside = c + sign * 1e-6
                holes = []
                for bj, (lo2, hi2, _) in enumerate(boxes):   # same conductor just outside this face: not exterior
                    if bj != bi and lo2[ax] < outside < hi2[ax]:
                        holes.append((lo2[ua], lo2[va], hi2[ua], hi2[va]))
                key = (ax, round(c, 7), sign)
                holes += emitted.get(key, [])                 # coplanar overlap with a face already emitted
                for rr in rect_minus(r, holes):
                    emitted.setdefault(key, []).append(rr)
                    faces.append((ax, c, sign, rr, bmd))
    # split faces that cross a dielectric interface (only x / y normals can: their v axis is z)
    out = []
    for ax, c, sign, (u1, v1, u2, v2), bmd in faces:
        if ax == 2:
            out.append((ax, c, sign, (u1, v1, u2, v2), bmd))
            continue
        cuts = [v1] + [z for z in iface_z if v1 + EPS < z < v2 - EPS] + [v2]
        for a, b in zip(cuts, cuts[1:]):
            out.append((ax, c, sign, (u1, a, u2, b), bmd))
    return out


def face_corners(ax, c, r):
    u1, v1, u2, v2 = r
    if ax == 0:
        return (c, u1, v1), (c, u2, v1), (c, u1, v2)
    if ax == 1:
        return (u1, c, v1), (u2, c, v1), (u1, c, v2)
    return (u1, v1, c), (u2, v1, c), (u1, v2, c)


def build_problem(path, a):
    (w1, w2), media, conds = parse_cap3d(path)
    return build_geometry((w1, w2), media, conds, a, os.path.basename(path))


def build_geometry(window, media, conds, a, title="geometry"):
    """FastCap2 problem from conductors {name: [(lo, hi[, panel size]), ...]} in the layered dielectric `media`
    [(name, eps, z_top), ...] (bottom to top).  a: mesh, diel_mesh, margin, depth, tol, uniform.
    Used for CAP3D windows (build_problem) and by the captable generator (same setup, synthetic geometry)."""
    import fastcap2 as fc
    w1, w2 = window
    if a.uniform:
        media = [("UNIFORM", a.uniform, media[-1][2])]
    elif getattr(media, "coats", None):
        return build_geometry_coated(window, media, conds, a, title)
    iface_z = [ztop for _, _, ztop in media[:-1]]          # the topmost z_top is the window top, not an interface
    p = fc.Problem(title=title)
    p.iter_tol = a.tol
    p.expansion_order = 2
    if a.depth is not None:
        p.partitioning_depth = a.depth
    npan = {"cond": 0, "diel": 0}
    # conductors: one Surface per (conductor, dielectric), all in group = conductor name -> one conductor each
    for name, boxes in conds.items():
        by_eps = {}
        for ax, c, sign, r, bmd in conductor_faces(boxes, iface_z):
            if ax == 2:
                zprobe = c + sign * 1e-6
            else:
                zprobe = (r[1] + r[3]) / 2
            by_eps.setdefault(medium_at(media, zprobe), []).append((ax, c, r, bmd))
        for eps, fl in by_eps.items():
            s = fc.Surface(); s.name = name
            for ax, c, r, bmd in fl:
                p0, p1, p2 = face_corners(ax, c, r)
                md = bmd if bmd else a.mesh
                s.add_meshed_quad(p0, p1, p2, max_dim=md, edge_fraction=0.25)
            p.add(s, group=name.replace("%", "_"), outside_perm=eps)
            npan["cond"] += len(fl)
    # dielectric interfaces
    X1, Y1, X2, Y2 = w1[0] - a.margin, w1[1] - a.margin, w2[0] + a.margin, w2[1] + a.margin
    allboxes = [(bx[0], bx[1]) for bs in conds.values() for bx in bs]
    zc = [z for lo, hi in allboxes for z in (lo[2], hi[2])]
    zmin, zmax = min(zc), max(zc)
    for k, z in enumerate(iface_z):
        e_below, e_above = media[k][1], media[k + 1][1]
        if abs(e_below - e_above) < 1e-12:
            continue                                         # same permittivity both sides: no interface needed
        holes = [(lo[0], lo[1], hi[0], hi[1]) for lo, hi in allboxes if lo[2] - EPS <= z <= hi[2] + EPS]
        near = zmin - 1.0 <= z <= zmax + 1.0
        md = a.diel_mesh if near else 4 * a.diel_mesh
        s = fc.Surface(); s.name = f"diel{k}"
        n = 0
        for r in rect_minus((X1, Y1, X2, Y2), holes):
            p0, p1, p2 = face_corners(2, z, r)
            s.add_meshed_quad(p0, p1, p2, max_dim=md)
            n += 1
        # reference point below the plane = inside; inside_perm = medium below, outside_perm = medium above
        p.add(s, kind=fc.Problem.DIELEC, inside_perm=e_below, outside_perm=e_above,
              r=((X1 + X2) / 2, (Y1 + Y2) / 2, z - 0.5), ref_point_inside=True)
        npan["diel"] += n
    return p, list(conds), npan


# ---------------------------------------------------------------- conformal coatings (Dec 27)
class Coats:
    """Where the coatings are, and the permittivity at a point.  coats: {layer: (z_bottom, z_top, [(name, eps, side,
    top), ...])} innermost first, side / top summed so far -- as Stack.py gives them.  A box whose z extent is a
    coated layer's gets one shell per coating: the box grown by `side` in x and y and by `top` upward (the bottom stays
    at the wire's bottom).  Same rule as OpenROAD's fsv (Scene.cpp stackShells)."""
    CELL = 2.0

    def __init__(self, media, conds, near=None):
        """near: (x1, y1, x2, y2) -- coat only the wires that reach into this box (the rest solve uncoated)"""
        self.media = media
        self.levels = []                                     # [(eps, [boxes], layer, depth)]
        coats = media.coats
        for lay, (z0, z1, shells) in coats.items():
            base = [(b[0], b[1]) for bs in conds.values() for b in bs
                    if abs(b[0][2] - z0) < 1e-6 and abs(b[1][2] - z1) < 1e-6
                    and (near is None or (b[0][0] < near[2] and b[1][0] > near[0] and b[0][1] < near[3] and b[1][1] > near[1]))]
            if not base:
                continue
            for d, (name, eps, side, top) in enumerate(shells):
                grown = [([lo[0] - side, lo[1] - side, lo[2]], [hi[0] + side, hi[1] + side, hi[2] + top])
                         for lo, hi in base]
                self.levels.append((eps, grown, lay, d))
        self.levels.sort(key=lambda L: L[3])                 # innermost first: the first shell containing a point wins
        self.grid = []
        for eps, boxes, _, _ in self.levels:
            g = {}
            for i, (lo, hi) in enumerate(boxes):
                for cx in range(int(lo[0] // self.CELL), int(hi[0] // self.CELL) + 1):
                    for cy in range(int(lo[1] // self.CELL), int(hi[1] // self.CELL) + 1):
                        g.setdefault((cx, cy), []).append(i)
            self.grid.append(g)

    def eps_at(self, p):
        key = (int(p[0] // self.CELL), int(p[1] // self.CELL))
        for (eps, boxes, _, _), g in zip(self.levels, self.grid):
            for i in g.get(key, ()):
                lo, hi = boxes[i]
                if lo[0] < p[0] < hi[0] and lo[1] < p[1] < hi[1] and lo[2] < p[2] < hi[2]:
                    return eps
        return medium_at(self.media, p[2])

    def z_cuts(self):
        return sorted({z for _, boxes, _, _ in self.levels for lo, hi in boxes for z in (lo[2], hi[2])})


def _probe(ax, c, sign, r, side):
    """the face's centre moved 1e-6 um off the face: side +1 = the way the face points, -1 = the other way"""
    u, v = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
    q = c + side * sign * 1e-6
    return (q, u, v) if ax == 0 else (u, q, v) if ax == 1 else (u, v, q)


def build_geometry_coated(window, media, conds, a, title):
    """build_geometry for a stack with conformal coatings (Stack.py CONFORMAL lines).  On top of the layered setup:
      - every face of a conductor takes the permittivity of what is just outside it (a coating or the layer)
      - each coating's outer boundary is a dielectric interface (coating inside, what is outside it outside),
        minus where a conductor or an inner coating touches it; panels at the wire mesh (they hug the wires)
      - the flat interfaces get holes where a coating crosses them (the coating's own faces take over there)"""
    import fastcap2 as fc
    w1, w2 = window
    C = Coats(media, conds, getattr(a, "coat_near", None))
    iface_z = [ztop for _, _, ztop in media[:-1]]
    cuts = sorted(set(iface_z) | set(C.z_cuts()))
    p = fc.Problem(title=title)
    p.iter_tol = a.tol
    p.expansion_order = 2
    if a.depth is not None:
        p.partitioning_depth = a.depth
    npan = {"cond": 0, "diel": 0, "coat": 0}
    for name, boxes in conds.items():
        by_eps = {}
        for ax, c, sign, r, bmd in conductor_faces(boxes, cuts):
            by_eps.setdefault(C.eps_at(_probe(ax, c, sign, r, +1)), []).append((ax, c, r, bmd))
        for eps, fl in by_eps.items():
            s = fc.Surface(); s.name = name
            for ax, c, r, bmd in fl:
                p0, p1, p2 = face_corners(ax, c, r)
                s.add_meshed_quad(p0, p1, p2, max_dim=bmd if bmd else a.mesh, edge_fraction=0.25)
            p.add(s, group=name.replace("%", "_"), outside_perm=eps)
            npan["cond"] += len(fl)
    allboxes = [(bx[0], bx[1]) for bs in conds.values() for bx in bs]
    # coating boundaries
    other = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
    groups = {}
    for eps, boxes, lay, d in C.levels:
        inner = [bx for e2, b2, l2, d2 in C.levels if l2 == lay and d2 == d - 1 for bx in b2]
        touch = allboxes + inner
        for ax, c, sign, r, _ in conductor_faces(boxes, cuts):
            ua, va = other[ax]
            holes = [(lo[ua], lo[va], hi[ua], hi[va]) for lo, hi in touch if lo[ax] - EPS <= c <= hi[ax] + EPS]
            for rr in rect_minus(r, holes):
                e_in = C.eps_at(_probe(ax, c, sign, rr, -1))
                e_out = C.eps_at(_probe(ax, c, sign, rr, +1))
                if abs(e_in - eps) > 1e-12:              # inside is not this coating (another level wins there)
                    continue
                if abs(e_in - e_out) < 1e-12:
                    continue
                groups.setdefault((ax, round(c, 9), sign, e_in, e_out), []).append(rr)
    for (ax, c, sign, e_in, e_out), rects in groups.items():
        s = fc.Surface(); s.name = f"coat{len(groups)}"
        for rr in rects:
            p0, p1, p2 = face_corners(ax, c, rr)
            s.add_meshed_quad(p0, p1, p2, max_dim=a.mesh, edge_fraction=0.25)
        ref = [0.0, 0.0, 0.0]
        ref[ax] = c - sign * 1e-3                       # behind the plane = inside the coating
        ref[other[ax][0]] = (rects[0][0] + rects[0][2]) / 2
        ref[other[ax][1]] = (rects[0][1] + rects[0][3]) / 2
        p.add(s, kind=fc.Problem.DIELEC, inside_perm=e_in, outside_perm=e_out, r=tuple(ref), ref_point_inside=True)
        npan["coat"] += len(rects)
    # flat interfaces, with holes for conductors and coatings that cross them
    X1, Y1, X2, Y2 = w1[0] - a.margin, w1[1] - a.margin, w2[0] + a.margin, w2[1] + a.margin
    shellboxes = [bx for _, b2, _, _ in C.levels for bx in b2]
    zc = [z for lo, hi in allboxes for z in (lo[2], hi[2])]
    zmin, zmax = min(zc), max(zc)
    for k, z in enumerate(iface_z):
        e_below, e_above = media[k][1], media[k + 1][1]
        if abs(e_below - e_above) < 1e-12:
            continue
        holes = [(lo[0], lo[1], hi[0], hi[1]) for lo, hi in allboxes + shellboxes if lo[2] - EPS <= z <= hi[2] + EPS]
        near = zmin - 1.0 <= z <= zmax + 1.0
        md = a.diel_mesh if near else 4 * a.diel_mesh
        s = fc.Surface(); s.name = f"diel{k}"
        n = 0
        for r in rect_minus((X1, Y1, X2, Y2), holes):
            p0, p1, p2 = face_corners(2, z, r)
            s.add_meshed_quad(p0, p1, p2, max_dim=md)
            n += 1
        p.add(s, kind=fc.Problem.DIELEC, inside_perm=e_below, outside_perm=e_above,
              r=((X1 + X2) / 2, (Y1 + Y2) / 2, z - 0.5), ref_point_inside=True)
        npan["diel"] += n
    return p, list(conds), npan


def solve_window(task):
    w, a = task
    path = os.path.join(a.dir, "cap3d", w + ".cap3d")
    t0 = time.time()
    p, names, nrect = build_problem(path, a)
    cm = np.array(p.solve()) * 1e-6 * 1e15            # um geometry -> F scaled to fF (same as Fc_Helpers.solve)
    fcn = [n.split("%")[0] for n in p.conductors()]
    return dict(window=w, dir=os.path.abspath(a.dir), mesh=a.mesh, diel_mesh=a.diel_mesh, margin=a.margin,
                depth=a.depth, uniform=a.uniform, tol=a.tol, smoke=a.smoke, names=fcn, C=cm.tolist(),
                face_rects=nrect, sec=time.time() - t0)


# ---------------------------------------------------------------- compare
def compare(rows):
    sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
    try:
        import Spef_Lite
    except ImportError:
        raise SystemExit("needs Spef_Lite.py (from the pex folder) next to this script or in its parent folder")
    allrel = []
    for r in rows:
        names, C = r["names"], np.array(r["C"])
        lab = os.path.join(r["dir"], "labels_rwcap", r["window"] + ".spef")
        rt, rc = Spef_Lite.read(lab)
        rp = os.path.join(r["dir"], "labels_raphael", r["window"] + ".spef")
        pt = Spef_Lite.read(rp)[0] if os.path.exists(rp) else {}
        tag = ("SMOKE " if r["smoke"] else "") + (f"uniform eps {r['uniform']} " if r["uniform"] else "layered ")
        print(f"\n== {r['window']}  ({tag}mesh {r['mesh']}, diel {r['diel_mesh']}, margin {r['margin']}, "
              f"depth {r['depth']}, {r['sec']:.0f} s)")
        print(f"   {'net':<34}{'FastCap2':>10}{'RWCap':>10}{'Raphael':>10}{'FC2 err':>9}")
        rel = []
        for i, n in enumerate(names):
            if n == "GROUND" or n not in rt or rt[n] <= 0:
                continue
            f, t = C[i, i], rt[n] * 1e3
            ph = pt.get(n)
            e = f / t - 1
            rel.append(e)
            print(f"   {n[:33]:<34}{f:10.4f}{t:10.4f}{(ph * 1e3 if ph else float('nan')):10.4f}{100 * e:+8.1f}%")
        cr = []
        for (x, y), v in rc.items():
            if x in names and y in names and v * 1e3 > 0.005:
                cr.append(-C[names.index(x), names.index(y)] / (v * 1e3) - 1)
        ab = sorted(abs(e) for e in rel)
        if ab:
            print(f"   totals: mean|err| {100 * np.mean(ab):.1f}%  max {100 * ab[-1]:.1f}%  mean(signed) {100 * np.mean(rel):+.1f}%"
                  + (f"   couplings > 0.005 fF: n={len(cr)} mean|err| {100 * np.mean(np.abs(cr)):.1f}%"
                     f"  mean(signed) {100 * np.mean(cr):+.1f}%" if cr else ""))
        allrel += rel
    if len(rows) > 1 and allrel:
        print(f"\nALL: totals n={len(allrel)} mean|err| {100 * np.mean(np.abs(allrel)):.1f}%  "
              f"mean(signed) {100 * np.mean(allrel):+.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("windows", nargs="?", default="", help="comma list, e.g. W10,W100")
    ap.add_argument("--dir", default=".", help="CapBench split folder (has cap3d/, labels_rwcap/)")
    ap.add_argument("--mesh", type=float, default=0.08)
    ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--depth", type=int, default=None, help="FastCap2 partitioning depth (default: automatic)")
    ap.add_argument("--tol", type=float, default=1e-3, help="GMRES tolerance")
    ap.add_argument("--uniform", type=float, default=None, help="one permittivity everywhere (instead of the layers)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="coarse mesh, only to see the script runs")
    ap.add_argument("--summary", action="store_true", help="compare every solve in Fc_Cap3d.jsonl")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.smoke:
        a.mesh, a.diel_mesh, a.margin = 0.3, 1.0, 0.5
    if a.summary:
        compare([json.loads(l) for l in open(a.out) if l.strip()]); sys.exit()
    ws = [w.strip() for w in a.windows.split(",") if w.strip()]
    if not ws:
        ap.error("give window names (e.g. W10,W100) or --summary")
    print(f"{len(ws)} window(s), {a.jobs} at a time -> {a.out}", flush=True)
    new = []
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        for r in ex.map(solve_window, [(w, a) for w in ws]):
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"  solved {r['window']} in {r['sec']:.0f} s  ({len(r['names'])} conductors, "
                  f"{r['face_rects']['cond']} conductor rects, {r['face_rects']['diel']} dielectric rects)", flush=True)
            new.append(r)
    compare(new)