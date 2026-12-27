#!/usr/bin/env python3
"""Ground step 1: how much does each net's capacitance to the substrate depend on how big the substrate plate is,
in real CapBench windows?  (Lone li1 wire: +50% from a window-sized plate to one 20 um larger on each side.)

Every window is solved in FastCap2 exactly as Fc_Cap3d.py does (same conductors, layered dielectric, mesh), except
that the GROUND plate (the substrate) is made larger by --margins (um on each side; 0 = CapBench's plate, the window
size).  The dielectric planes are extended with it.  Outside the window the plate and the dielectric planes use
coarser panels (nothing there but the plate).

    python3 Ground_Plate_Study.py W0,W1,W10,W100,W1000 --dir capbench/small --jobs 2      # solve (resumable)
    python3 Ground_Plate_Study.py --summary --dir capbench/small                           # tables

Per net: substrate = -C[net, GROUND]; "open" = what FastCap2 sends to infinity (row sum); RWCap ground = RWCap
total minus all RWCap couplings (substrate + RWCap's box walls).  Nets are grouped by how far their metal is from
the edge of the window's metal area (the window minus 0.45 um): edge nets see empty space outside the window,
where a real chip has more metal, so a large plate overstates them.  Interior nets are the ones to trust.

--mirror: the window is also surrounded by 8 mirror copies of itself (reflected across its edges), joined into one
conductor OUTSIDE (coarser panels).  Then nets at the window edge see realistic metal beyond it, as on a chip, and
field to that metal counts as coupling, not ground.  The plate then has to reach under the copies: use margins of
at least the window size (5.4 um), e.g. --margins 5.4,10,20.

Results: Ground_Plate_Study.jsonl (one line per window, margin and mirror on/off).
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, json, os, sys, time
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import Fc_Cap3d as F

OUT = os.path.join(HERE, "Ground_Plate_Study.jsonl")
MARGINS = (0.0, 5.0, 10.0, 20.0)
INSET = 0.45          # CAP3D window is this much larger than the metal area on each side


def ring(lo, hi, grow):
    """4 rectangles (x1, y1, x2, y2) between rect lo..hi and the rect grown by `grow`"""
    (x1, y1), (x2, y2) = lo, hi
    X1, Y1, X2, Y2 = x1 - grow, y1 - grow, x2 + grow, y2 + grow
    return [(X1, Y1, X2, y1), (X1, y2, X2, Y2), (X1, y1, x1, y2), (x2, y1, X2, y2)]


def rings(w1, w2, m):
    """graded rings around the window: (rect, panel size) out to m um: 0.25 up to 2 um, 0.5 up to 5, 1.0 up to 10,
    2.0 beyond"""
    out, done = [], 0.0
    for upto, md in ((2.0, 0.25), (5.0, 0.5), (10.0, 1.0), (1e9, 2.0)):
        if m <= done:
            break
        g = min(m, upto)
        lo, hi = (w1[0] - done, w1[1] - done), (w2[0] + done, w2[1] + done)
        out += [(r, md) for r in ring(lo, hi, g - done)]
        done = g
    return out


def mirror_tiles(conds, w1, w2, md):
    """8 mirror copies of every net (not GROUND), as boxes with panel size md"""
    out = []
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            if ix == 0 and iy == 0:
                continue
            for n, boxes in conds.items():
                if n == "GROUND":
                    continue
                for b in boxes:
                    lo, hi = list(b[0]), list(b[1])
                    for ax, i in ((0, ix), (1, iy)):
                        if i:
                            e = w1[ax] if i < 0 else w2[ax]
                            lo[ax], hi[ax] = 2 * e - hi[ax], 2 * e - lo[ax]
                    out.append((lo, hi, md))
    return out


def solve(task):
    w, m, mir, a = task
    import fastcap2 as fc
    t0 = time.time()
    (w1, w2), media, conds = F.parse_cap3d(os.path.join(a.dir, "cap3d", w + ".cap3d"))
    import Stack                                       # a window written from a coated stack: solve it with the coatings
    S = Stack.ACTIVE.MEDIA
    if S.coats and [round(m[2], 4) for m in media] == [round(m[2], 4) for m in S] and \
            [m[1] for m in media] == [m[1] for m in S]:
        media = S
    g = conds["GROUND"]
    if len(g) != 1:
        raise SystemExit(f"{w}: GROUND has {len(g)} blocks (expected one plate)")
    (glo, ghi) = g[0]
    if m > 0:
        # plate = the original block + graded rings (same z), abutting: shared faces are removed by conductor_faces
        conds["GROUND"] = [(glo, ghi)] + [([r[0], r[1], glo[2]], [r[2], r[3], ghi[2]], md)
                                          for r, md in rings((glo[0], glo[1]), (ghi[0], ghi[1]), m)]
    if mir:
        conds["OUTSIDE"] = mirror_tiles(conds, w1, w2, a.mirror_mesh)
    p, names, npan = F.build_geometry((w1, w2), media, conds, a, w)
    # dielectric planes beyond the window + a.margin, out to the plate + 1 um, coarse; holes where metal cuts them
    allboxes = [(bx[0], bx[1]) for bs in conds.values() for bx in bs]
    if m > 0:
        iface_z = [zt for _, _, zt in media[:-1]]
        inner = ((w1[0] - a.margin, w1[1] - a.margin), (w2[0] + a.margin, w2[1] + a.margin))
        grow = m + 1.0 - a.margin                          # from the full-mesh region out to plate edge + 1
        cx, cy = (w1[0] + w2[0]) / 2, (w1[1] + w2[1]) / 2
        for k, z in enumerate(iface_z):
            eb, ea = media[k][1], media[k + 1][1]
            if abs(eb - ea) < 1e-12:
                continue
            s = fc.Surface(); s.name = f"dielX{k}"
            holes = [(lo[0], lo[1], hi[0], hi[1]) for lo, hi in allboxes if lo[2] - F.EPS <= z <= hi[2] + F.EPS]
            for r, md in rings(inner[0], inner[1], grow):
                for rr in F.rect_minus(r, holes):
                    p0, p1, p2 = F.face_corners(2, z, rr)
                    s.add_meshed_quad(p0, p1, p2, max_dim=max(md, a.diel_mesh))
                    npan["diel"] += 1
            p.add(s, kind=fc.Problem.DIELEC, inside_perm=eb, outside_perm=ea, r=(cx, cy, z - 0.5), ref_point_inside=True)
    C = np.array(p.solve()) * 1e-6 * 1e15
    fcn = [n.split("%")[0] for n in p.conductors()]
    return dict(window=w, plate_margin=m, mirror=mir, mirror_mesh=a.mirror_mesh if mir else None, mesh=a.mesh, diel_mesh=a.diel_mesh, margin=a.margin, tol=a.tol,
                names=fcn, C=C.tolist(), rects=npan, sec=time.time() - t0)


def edge_dist(boxes, w1, w2):
    """smallest distance from the net's metal to the edge of the metal area (window minus INSET)"""
    X1, Y1, X2, Y2 = w1[0] + INSET, w1[1] + INSET, w2[0] - INSET, w2[1] - INSET
    return min(min(lo[0] - X1, lo[1] - Y1, X2 - hi[0], Y2 - hi[1]) for lo, hi in boxes)


def summary(a):
    for d in (a.pex, HERE, os.path.join(HERE, "..")):
        sys.path.insert(0, d)
    try:
        import Spef_Lite
    except ImportError:
        raise SystemExit("needs Spef_Lite.py from the pex folder: give --pex /path/to/SAM_PEX")
    rows = [json.loads(l) for l in open(a.out) if l.strip()]
    by = {}
    for r in rows:
        if bool(r.get("mirror")) == a.mirror:
            by.setdefault(r["window"], {})[r["plate_margin"]] = r
    margins = sorted({r["plate_margin"] for r in rows if bool(r.get("mirror")) == a.mirror})
    P = []
    P.append("Substrate capacitance per net vs plate size (FastCap2), and RWCap's ground (total - couplings).")
    P.append("All values fF.  sub(m) = -C[net, GROUND] with the plate m um larger on each side than the window.")
    P.append(("MIRROR: window surrounded by 8 mirror copies of itself (one conductor OUTSIDE); out = -C[net, OUTSIDE]"
              if a.mirror else "no mirror copies (empty space around the window)") + "\n")
    groups = {"edge <0.5": [], "edge 0.5-1": [], "interior >=1": []}
    tot = {"total_fc": 0.0, "rw_total": 0.0, "rw_ground": 0.0, **{m: 0.0 for m in margins}}
    for w in sorted(by, key=lambda s: int(s[1:])):
        R = by[w]
        (w1, w2), media, conds = F.parse_cap3d(os.path.join(a.dir, "cap3d", w + ".cap3d"))
        rt, rc = Spef_Lite.read(os.path.join(a.dir, "labels_rwcap", w + ".spef"))
        rwc = {}
        for (x, y), v in rc.items():
            rwc[x] = rwc.get(x, 0) + v * 1e3
            rwc[y] = rwc.get(y, 0) + v * 1e3
        P.append(f"== {w}   (solve times: " + ", ".join(f"m{m:g} {R[m]['sec']:.0f}s" for m in margins if m in R) + ")")
        P.append(f"   {'net':<30}{'edge':>6}{'RW tot':>9}{'RW gnd':>9}" + "".join(f"{'sub' + format(m, 'g'):>9}" for m in margins)
                 + f"{('out' if a.mirror else 'open') + format(margins[0], 'g'):>8}")
        base = R.get(margins[0])
        if base is None:
            continue
        for i, n in enumerate(base["names"]):
            if n == "GROUND" or n not in rt or rt[n] <= 0:
                continue
            d = edge_dist(conds[n], w1, w2) if n in conds else float("nan")
            subs = []
            for m in margins:
                if m in R:
                    r = R[m]; j = r["names"].index(n); gi = r["names"].index("GROUND")
                    subs.append(-r["C"][j][gi])
                else:
                    subs.append(float("nan"))
            C0 = np.array(base["C"]); j0 = base["names"].index(n)
            open0 = (-C0[j0][base["names"].index("OUTSIDE")]) if a.mirror else C0[j0].sum()
            T = rt[n] * 1e3
            G = T - rwc.get(n, 0.0)
            P.append(f"   {n[:29]:<30}{d:6.2f}{T:9.4f}{G:9.4f}" + "".join(f"{s:9.4f}" for s in subs) + f"{open0:8.4f}")
            grp = "edge <0.5" if d < 0.5 else ("edge 0.5-1" if d < 1.0 else "interior >=1")
            groups[grp].append(dict(T=T, G=G, subs=subs, fc_tot=C0[j0, j0]))
            tot["rw_total"] += T; tot["rw_ground"] += G; tot["total_fc"] += C0[j0, j0]
            for m, s in zip(margins, subs):
                if not np.isnan(s):
                    tot[m] += s
        P.append("")
    P.append("== by distance from the window's metal edge  (sums over nets; % = of the RWCap net totals)")
    P.append(f"   {'group':<14}{'nets':>5}{'RW gnd %':>10}" + "".join(f"{'sub' + format(m, 'g') + ' %':>10}" for m in margins)
             + "".join(f"{'x' + format(m, 'g'):>8}" for m in margins[1:]) + "   (x m = sub(m) / sub(0), median per net)")
    for gname, L in groups.items():
        if not L:
            continue
        T = sum(x["T"] for x in L)
        line = f"   {gname:<14}{len(L):5d}{100 * sum(x['G'] for x in L) / T:10.2f}"
        for k, m in enumerate(margins):
            line += f"{100 * sum(x['subs'][k] for x in L) / T:10.2f}"
        for k, m in enumerate(margins[1:], 1):
            rat = [x["subs"][k] / x["subs"][0] for x in L if x["subs"][0] > 1e-6 and not np.isnan(x["subs"][k])]
            line += f"{np.median(rat):8.3f}" if rat else f"{'-':>8}"
        P.append(line)
    T = tot["rw_total"]
    P.append(f"   {'all':<14}{sum(len(L) for L in groups.values()):5d}{100 * tot['rw_ground'] / T:10.2f}"
             + "".join(f"{100 * tot[m] / T:10.2f}" for m in margins))
    txt = "\n".join(P)
    open(os.path.splitext(a.out)[0] + ("_Mirror" if a.mirror else "") + "_Summary.txt", "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("windows", nargs="?", default="")
    ap.add_argument("--dir", default=".")
    ap.add_argument("--margins", default=",".join(f"{m:g}" for m in MARGINS))
    ap.add_argument("--mesh", type=float, default=0.08)
    ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--margin", type=float, default=1.0, help="dielectric planes at full mesh: window + this")
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--pex", default=os.path.join(HERE, "..", "..", "SAM_PEX", "Tools"), help="pex folder (for Spef_Lite.py)")
    ap.add_argument("--mirror", action="store_true", help="surround the window with 8 mirror copies (see above)")
    ap.add_argument("--mirror-mesh", type=float, default=0.15, help="panel size on the mirror copies")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    a.uniform = None
    if a.summary:
        summary(a); sys.exit()
    ws = [w.strip() for w in a.windows.split(",") if w.strip()]
    ms = [float(x) for x in a.margins.split(",")]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            if l.strip():
                r = json.loads(l); done.add((r["window"], r["plate_margin"], bool(r.get("mirror"))))
    tasks = [(w, m, a.mirror, a) for w in ws for m in ms if (w, m, a.mirror) not in done]
    print(f"{len(tasks)} solves to do ({len(done)} already in {a.out}), {a.jobs} at a time", flush=True)
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        for f in cf.as_completed([ex.submit(solve, t) for t in tasks]):
            r = f.result()
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"  {r['window']} plate +{r['plate_margin']:g} um{' mirror' if r['mirror'] else ''}: {r['sec']:.0f} s  "
                  f"({r['rects']['cond']} conductor rects, {r['rects']['diel']} dielectric rects)", flush=True)