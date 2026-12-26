#!/usr/bin/env python3
"""Generate the SAME-LAYER coupling captable with FastCap2, on the stack in the stack file (default CapBench Sky130HD).

Uses Fc_Cap3d.build_geometry -- the solver setup checked against RWCap on CapBench windows (layered dielectric,
one face per conductor surface, permittivity per face) -- on simple two-wire geometries.

    python3 Captable_Gen.py --list                         # the grid: layers x widths x spacings x vertical states
    python3 Captable_Gen.py --jobs 12                      # solve everything not solved yet (li1..met4)
    python3 Captable_Gen.py --layers met1 --jobs 12        # one layer
    python3 Captable_Gen.py --summary                      # what is solved, per layer / width / state
    python3 Captable_Gen.py --write captable_capbench.cfg  # captable with a width axis (needs pex width support)
    python3 Captable_Gen.py --write captable_capbench.cfg --width-any
                                                           # WIDTH ANY, minimum-width curves: works with pex today
    python3 Captable_Gen.py --smoke --layers met1          # tiny / coarse: only to see the script runs

Geometry of one case (layer, width w, spacing s, state):
  A and B: two parallel wires on the layer, both width w, edge spacing s, length L
  SUB: the substrate plate, as in the CAP3D windows (z -0.01 .. 0.09)
  ENV: for BELOW / ABOVE / BOTH, a SOLID plane of the next layer down / up (its real height and thickness)
  dielectric: CapBench's 13 flat layers (from the CAP3D <plate_medium> list)
  planes and the substrate extend MARGIN beyond the wires; they are meshed finely only near the wires
Per-um coupling from two lengths, c = (C_AB(L2) - C_AB(L1)) / (L2 - L1): the wire ends cancel.  Only the off-diagonal
C_AB is used (the diagonal of an open-boundary solve includes capacitance to infinity, see Fc_Cap3d results).
States that do not exist are skipped: li1 has nothing below it (BELOW / BOTH), the top layer nothing above.

DENSITY and BLOCKTABLE are not generated here yet: --write fills them with the met1 study values (study_v1:
f = 1 - exp(-6.6 d); blocker fractions), which are ratios, not absolute numbers.

Results: Captable_Gen.jsonl, one line per solve, keyed by a hash of the case + settings (never redone).
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, math, os, sys, time
import concurrent.futures as cf
import types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# The process stack and the study grids come from the stack file (Solver_Setup/Stack.py: $SAMPEX_STACK, else
# Stacks/Stack_Capbench.cfg).  Every other study takes them from here (import Captable_Gen as G).
import Stack
STACK = Stack.ACTIVE
MEDIA = STACK.MEDIA                    # dielectric layers bottom to top: (name, eps_r, z_top um)
SUB_Z = STACK.SUB_Z                    # the substrate plate (z bottom, z top)
LAYERS = STACK.LAYERS                  # metal layers bottom to top: z bottom, thickness t, min width w, min spacing s
ORDER = STACK.ORDER
SPACINGS = STACK.SPACINGS              # same-layer grid per layer
WIDTHS = STACK.WIDTHS
STATES = ("NONE", "BELOW", "ABOVE", "BOTH")
DEFAULT_LAYERS = STACK.CAPTABLE_LAYERS
MARGIN = 2.0
states_for = STACK.states_for


def make_cases(layers):
    C = {}
    for lay in layers:
        for w in WIDTHS[lay]:
            for s in SPACINGS[lay]:
                for st in states_for(lay):
                    C[f"{lay}/w{w:g}/s{s:g}/{st}"] = dict(layer=lay, w=w, s=s, state=st)
    return C


# ---------------------------------------------------------------- geometry
def graded_slab(lo_xy, hi_xy, z1, z2, fine_xy, fine, coarse):
    """a slab as up to 5 boxes of one conductor: fine panels inside fine_xy, coarse outside.  The shared faces of
    the boxes are removed by Fc_Cap3d.conductor_faces, so this is one closed surface."""
    X1, Y1 = lo_xy; X2, Y2 = hi_xy
    fx1, fy1, fx2, fy2 = max(fine_xy[0], X1), max(fine_xy[1], Y1), min(fine_xy[2], X2), min(fine_xy[3], Y2)
    out = [([fx1, fy1, z1], [fx2, fy2, z2], fine)]
    for a, b in (((X1, Y1), (X2, fy1)), ((X1, fy2), (X2, Y2)), ((X1, fy1), (fx1, fy2)), ((fx2, fy1), (X2, fy2))):
        if b[0] - a[0] > 1e-9 and b[1] - a[1] > 1e-9:
            out.append(([a[0], a[1], z1], [b[0], b[1], z2], coarse))
    return out


def build(case, L, mesh):
    lay = LAYERS[case["layer"]]
    w, s, z0, t = case["w"], case["s"], lay["z"], lay["t"]
    wB = case.get("wB", w)                     # Width_Study.py: B wider / narrower than A
    m = min(mesh, min(w, wB, t) / 2)
    yA1, yA2, yB1, yB2 = 0.0, w, w + s, w + s + wB
    conds = {"A": [([0, yA1, z0], [L, yA2, z0 + t], m)], "B": [([0, yB1, z0], [L, yB2, z0 + t], m)]}
    X1, X2, Y1, Y2 = -MARGIN, L + MARGIN, yA1 - MARGIN, yB2 + MARGIN

    def plane(z1, z2):
        h = z1 - (z0 + t) if z1 >= z0 + t else z0 - z2        # gap between the plane and the wires
        gr = h + 0.2
        return graded_slab((X1, Y1), (X2, Y2), z1, z2, (-gr, yA1 - gr, L + gr, yB2 + gr),
                           max(2 * m, h / 3), max(8 * m, h))
    conds["SUB"] = plane(*SUB_Z)
    env = []
    i = ORDER.index(case["layer"])
    if case["state"] in ("BELOW", "BOTH"):
        b = LAYERS[ORDER[i - 1]]
        env += plane(b["z"], b["z"] + b["t"])
    if case["state"] in ("ABOVE", "BOTH"):
        u = LAYERS[ORDER[i + 1]]
        env += plane(u["z"], u["z"] + u["t"])
    if env:
        conds["ENV"] = env
    window = ([X1, Y1, SUB_Z[0]], [X2, Y2, MEDIA[-1][2]])
    return window, conds


def lengths(args, case=None):
    """the two lengths whose difference gives the per-um value; a far row wider than HALO (stack FAR_LENGTHS):
    lines FAR_LENGTHS x the spacing long, because short lines underestimate there"""
    if case is not None and STACK.far_long(case["s"]):
        a, b = STACK.FAR_LENGTHS
        return (round(a * case["s"], 6), round(b * case["s"], 6))
    return (0.68, 1.36) if args.smoke else (1.5, 3.0)


def run_lengths(case):
    """a far row's extra lengths for its short-run factor (stack FAR_RUNS x the spacing)"""
    if not STACK.far_long(case["s"]):
        return ()
    return tuple(round(r * case["s"], 6) for r in STACK.FAR_RUNS)


def settings(args, case=None):
    mesh, diel_mesh = (0.3, 1.0) if args.smoke else (args.mesh, args.diel_mesh)
    if case is not None and STACK.far_long(case["s"]):   # far rows: panels scaled with the spacing (long lines)
        mesh = max(mesh, round(STACK.FAR_MESH[0] * case["s"], 6))
        diel_mesh = max(diel_mesh, round(STACK.FAR_MESH[1] * case["s"], 6))
    return types.SimpleNamespace(mesh=mesh, diel_mesh=diel_mesh,
                                 margin=args.margin, depth=args.depth, tol=args.tol, uniform=None)


def key(cid, case, L, args):
    st = settings(args, case)
    blob = json.dumps([case, round(L, 6), st.mesh, st.diel_mesh, st.margin, st.depth, st.tol, MEDIA, LAYERS, SUB_Z,
                       MARGIN], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def run_one(task):
    cid, case, L, args = task
    import Fc_Cap3d
    st = settings(args, case)
    window, conds = build(case, L, st.mesh)
    t0 = time.time()
    p, names, nrect = Fc_Cap3d.build_geometry(window, MEDIA, conds, st, cid)
    C = np.array(p.solve()) * 1e-6 * 1e15
    fn = [n.split("%")[0] for n in p.conductors()]
    iA = fn.index("A")
    row = {n: float(-C[iA, j]) for j, n in enumerate(fn) if j != iA}
    return dict(case=cid, L=L, key=key(cid, case, L, args), AB=row["B"], rowA=row,
                to_inf=float(C[iA].sum()), rects=nrect, sec=time.time() - t0)


def load(path):
    """results by key; a half-written line (a run killed while writing) is skipped, and two lines glued together
    (a file whose last line had no newline before more were appended) are split"""
    res = {}
    if os.path.exists(path):
        dec = json.JSONDecoder()
        for line in open(path):
            line = line.strip()
            at = 0
            while at < len(line):
                try:
                    r, end = dec.raw_decode(line, at)
                except ValueError:
                    print(f"warning: {path}: skipped a broken line", file=sys.stderr)
                    break
                res[r["key"]] = r
                at = end
                while at < len(line) and line[at] in " \t":
                    at += 1
    return res


def per_um(cases, res, args):
    out = {}
    for cid, c in cases.items():
        L1, L2 = lengths(args, c)
        r1, r2 = res.get(key(cid, c, L1, args)), res.get(key(cid, c, L2, args))
        if r1 and r2:
            out[cid] = dict(c=(r2["AB"] - r1["AB"]) / (L2 - L1), sec=r1["sec"] + r2["sec"])
    return out


# ---------------------------------------------------------------- summary / write
def summary(cases, res, args):
    pu = per_um(cases, res, args)
    print(f"solved {len(pu)} of {len(cases)} cases (per-um coupling, fF/um; ratio = state / NONE)")
    for lay in [l for l in ORDER if any(c["layer"] == l for c in cases.values())]:
        for w in WIDTHS[lay]:
            sts = states_for(lay)
            rows = []
            for s in SPACINGS[lay]:
                vals = [pu.get(f"{lay}/w{w:g}/s{s:g}/{st}") for st in sts]
                if any(vals):
                    none = vals[0]["c"] if vals[0] else None
                    cells = []
                    for st, v in zip(sts, vals):
                        if not v:
                            cells.append(f"{'-':>16}")
                        elif st == "NONE" or not none:
                            cells.append(f"{v['c']:10.5f}      ")
                        else:
                            cells.append(f"{v['c']:10.5f} {v['c'] / none:5.3f}")
                    rows.append(f"    s {s:<6g}" + "".join(cells))
            if rows:
                print(f"\n  {lay}  width {w:g}" + "".join(f"{st:>16}" for st in sts))
                print("\n".join(rows))
    tot = sum(v["sec"] for v in pu.values())
    print(f"\ntotal solve time so far {tot / 3600:.1f} core-hours")


def write(cases, res, args):
    pu = per_um(cases, res, args)
    sys.path.insert(0, os.path.join(HERE, "..", "..", "SAM_PEX", "Tools")); sys.path.insert(0, os.path.join(HERE, ".."))
    lines = [f"# captable for the {STACK.NAME} stack -- same-layer coupling from FastCap2 (Captable_Gen.py)",
             f"# layered dielectric ({len(MEDIA)} CAP3D plate media), substrate plate, per-um from lengths {lengths(args)}",
             "# DENSITY / BLOCKTABLE: met1 study values (study_v1, our earlier stack), not regenerated yet", ""]
    missing, negative = [], []
    for lay in [l for l in ORDER if any(c["layer"] == l for c in cases.values())]:
        widths = [WIDTHS[lay][0]] if args.width_any else WIDTHS[lay]
        for w in widths:
            for st in states_for(lay):
                pts = [(s, pu[f"{lay}/w{w:g}/s{s:g}/{st}"]["c"]) for s in SPACINGS[lay]
                       if f"{lay}/w{w:g}/s{s:g}/{st}" in pu]
                if len(pts) < len(SPACINGS[lay]):
                    missing.append(f"{lay} w{w:g} {st}: {len(pts)}/{len(SPACINGS[lay])}")
                if len(pts) < 2:
                    continue
                wtag = "ANY" if args.width_any else f"{w:g}"
                lines.append(f"CAPTABLE {lay} WIDTH {wtag} ENV {st}" + (f"    # curves of width {w:g}" if args.width_any else ""))
                for s, c in pts:
                    if c < 0:      # far rows: a near-zero coupling the solver put just below 0 (user, Dec 27: write 0)
                        negative.append(f"{lay} w{w:g} {st} s{s:g}: {c:.3g}")
                    lines.append(f"  {s:<8g} {max(c, 0.0):.8g}")
                lines.append("END")
        # DENSITY / BLOCKTABLE: the study's ratios (same for every layer, as in the dummy table)
        for d in ("BELOW", "ABOVE"):
            lines.append(f"DENSITY {lay} {d}    # study_v1 fit f = 1 - exp(-6.6 density)")
            for x in (0.0, 0.0625, 0.125, 0.25, 0.5, 0.75, 1.0):
                lines.append(f"  {x:<8g} {1.0 if x == 1.0 else 1 - math.exp(-6.6 * x):.6f}")
            lines.append("END")
        for st, k in {"NONE": 1.0, "BELOW": 0.75, "ABOVE": 0.60, "BOTH": 0.155}.items():
            lines.append(f"BLOCKTABLE {lay} ENV {st}    # study_v1 values (spacing, blocker width, fraction)")
            for s in (0.42, 0.56, 0.70, 1.00):
                for bw in (0.14, 0.42, 1.00):
                    lines.append(f"  {s:<6g} {bw:<6g} {min(1.0, 0.25 * (s / 0.56) ** 0.3 * (0.14 / bw) ** 0.35) * k:.6f}")
            lines.append("END")
        lines.append("")
    for lay in [l for l in ORDER if not any(c["layer"] == l for c in cases.values())]:
        # layers not generated (met5 by default): pex needs a curve for every declared layer.  met5's minimum
        # spacing (1.6 um) is beyond HALO (1.0), so this curve is never used; parallel-plate placeholder.
        # (A new stack's layer whose minimum spacing is beyond HALO: two rows from its minimum spacing, same formula.)
        t = LAYERS[lay]["t"]
        sps = SPACINGS.get(lay) or [LAYERS[lay]["s"], 2 * LAYERS[lay]["s"]]
        eps = 3.9 if STACK.PEX_EPS_R is None else STACK.PEX_EPS_R
        lines.append(f"CAPTABLE {lay} WIDTH ANY ENV NONE    # PLACEHOLDER (not generated; unused while HALO < {sps[0]:g})")
        lines += [f"  {sp:<8g} {8.854e-3 * eps * t / sp:.8g}" for sp in sps]
        lines.append("END")
    if negative:      # say so in the table and on screen
        lines.insert(3, "# rows solved just below 0 (solver noise at near-zero coupling) are written as 0: " + "; ".join(negative))
        print(f"note: {len(negative)} row(s) solved below 0 written as 0: " + "; ".join(negative))
    open(args.write, "w").write("\n".join(lines) + "\n")
    print(f"wrote {args.write}" + (" (WIDTH ANY, minimum-width curves)" if args.width_any else " (width axis)"))
    if missing:
        print("incomplete curves (written with the points that exist):\n  " + "\n  ".join(missing))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", default=",".join(DEFAULT_LAYERS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--mesh", type=float, default=0.08, help="wire panel size (um), as validated on CapBench")
    ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--margin", type=float, default=1.0, help="dielectric planes beyond the geometry (um)")
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--write", default=None, help="write a captable file from the solved cases")
    ap.add_argument("--width-any", action="store_true", help="with --write: WIDTH ANY, minimum-width curves")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.out = args.out or Stack.result_path("Captable_Gen_Smoke.jsonl" if args.smoke else "Captable_Gen.jsonl", HERE)
    layers = [l.strip() for l in args.layers.split(",") if l.strip()]
    bad = [l for l in layers if l not in LAYERS]
    if bad:
        ap.error(f"unknown layer(s) {bad}")
    cases = make_cases(layers)
    if args.list:
        for lay in layers:
            n = sum(1 for c in cases.values() if c["layer"] == lay)
            print(f"{lay:<5} widths {WIDTHS[lay]}  spacings {SPACINGS[lay]}  states {states_for(lay)}  -> {n} cases")
        print(f"{len(cases)} cases, {2 * len(cases)} solves")
        sys.exit()
    res = load(args.out)
    if args.summary:
        summary(cases, res, args); sys.exit()
    if args.write:
        write(cases, res, args); sys.exit()
    tasks = [(cid, c, L, args) for cid, c in cases.items() for L in lengths(args) if key(cid, c, L, args) not in res]
    tasks = Stack.pending(tasks, lambda t: t[0])
    # slow first: planes, then wide wires, then the longer length
    tasks.sort(key=lambda t: (t[1]["state"] == "BOTH", t[1]["state"] != "NONE", t[1]["w"], t[2]), reverse=True)
    print(f"{len(cases)} cases, {len(tasks)} solves to run, {args.jobs} at a time -> {args.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, args.jobs)) as ex:
        futs = [ex.submit(run_one, tk) for tk in tasks]
        for n, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            with open(args.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  [{n}/{len(tasks)}] {r['case']:<26} L={r['L']:.2f}  C_AB={r['AB']:.5f} fF  "
                  f"{r['sec']:.0f} s   ({time.time() - t0:.0f} s elapsed)", flush=True)
    summary(cases, load(args.out), args)