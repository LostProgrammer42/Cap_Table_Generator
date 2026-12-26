#!/usr/bin/env python3
"""Ends of same-layer facing stretches (new group "END"; changes no older group, case or table).

Why (Dec 18 same-layer diagnosis, HALO 2.0 run): pex's per-um table value is (C(3) - C(1.5)) / 1.5, so the field
around the ENDS of a facing stretch is cancelled on purpose.  On long stretches that hardly matters; on short ones it
does: stretches < 0.5 um come out at 0.69x RWCap (~175 fF missing), worst when a wire keeps going past the end of the
stretch (one wire continues: 0.65, at both ends: 0.55), and also at wide spacing (0.48-0.52).

    cd /home/stavan/PEX_Tool/Cap_Table_Generator
    python3 End_Study.py --list                 # cases and solve count
    python3 End_Study.py --jobs 8               # solve everything not solved yet (resumable: End_Study.jsonl)
    python3 End_Study.py --layers li1,met1 --jobs 8
    python3 End_Study.py --summary              # -> also written to End_Study_Summary.txt
    python3 End_Study.py --write endtable_capbench.cfg   # the end table pex reads (SAMELAYER_END_FILE)
    Send back: End_Study.jsonl and End_Study_Summary.txt

Geometry: two wires A and B on one layer, along x, facing each other across a gap s (y direction), over the CapBench
substrate plate (graded, 2 um margin, CapBench stack) -- the captable's NONE case.  Both at minimum width unless said.
The FACING STRETCH is x = 0 .. r (where both wires are).  At each end of the stretch:
  stop     both wires end there (lined up)
  A+o      wire B ends, wire A continues o um past it  (o = 0.25 / 0.5 / 1 / 2 / 4)
Cases per layer and spacing:
  stop|stop   r = 0.15, 0.3, 0.6, 1.2, 1.5, 3      (1.5 and 3 give the per-um value c exactly as the captable does)
  A+o|A+o     r = 0.15, 0.3, 0.6, 1.2, 3           (A sticks out at both ends, B is the short one)
  checks (not fitted):
    stop|A+1     r = 0.3, 1.2     one end of each kind: do the ends just add?
    A+1|B+1      r = 0.3, 1.2     staggered: A sticks out on the left, B on the right
    wide stop|stop and wide A+1|A+1   A at 2x minimum width (r = 1.5, 3 and 0.3, 1.2)
Spacings: 1x, 1.5x, 2.5x, 4x minimum and 2.0 um.
Result per case: extra = C_AB - c*r = what the ends add on top of the table value; per end = extra / 2 for the
symmetric cases.  If the per-end value does not depend on r, pex can add it at each end of every facing stretch.
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, os, statistics, sys, time, types
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Captable_Gen as G

GROUP = "END"
LAYERS = G.STACK.END_LAYERS               # stack file END_LAYERS (CapBench: li1 .. met4)
SMULT = [1.0, 1.5, 2.5, 4.0]
SABS = G.STACK.HALO                       # the widest spacing: pex's HALO (CapBench 2.0)
R_STOP = [0.15, 0.3, 0.6, 1.2, 1.5, 3.0]
R_OVER = [0.15, 0.3, 0.6, 1.2, 3.0]
OVERS = [0.25, 0.5, 1.0, 2.0, 4.0]
R_CHECK = [0.3, 1.2]
OUT = G.Stack.result_path("End_Study.jsonl", HERE)


def spacings(lay):
    m = G.LAYERS[lay]["s"]
    return [round(k * m, 4) for k in SMULT] + ([SABS] if SABS > 4 * m + 1e-9 else [])


def make_cases(layers):
    C = {}
    for lay in layers:
        wm = G.LAYERS[lay]["w"]
        for s in spacings(lay):
            base = f"{GROUP}/{lay}/s{s:g}"

            def add(name, r, left, right, wA=wm):
                C[f"{base}/{name}/r{r:g}"] = dict(layer=lay, s=s, r=r, left=left, right=right, wA=wA, wB=wm)
            for r in R_STOP:
                add("stop|stop", r, ("stop", 0), ("stop", 0))
            for o in OVERS:
                for r in R_OVER:
                    add(f"A+{o:g}|A+{o:g}", r, ("A", o), ("A", o))
            for r in R_CHECK:
                add("stop|A+1", r, ("stop", 0), ("A", 1.0))
                add("A+1|B+1", r, ("A", 1.0), ("B", 1.0))
                add("wide A+1|A+1", r, ("A", 1.0), ("A", 1.0), 2 * wm)
            for r in (1.5, 3.0):
                add("wide stop|stop", r, ("stop", 0), ("stop", 0), 2 * wm)
    return C


def build(case, mesh):
    lay = G.LAYERS[case["layer"]]
    s, r, z0, t = case["s"], case["r"], lay["z"], lay["t"]
    wA, wB = case["wA"], case["wB"]
    m = min(mesh, min(wA, wB, t) / 2)
    xa1, xa2, xb1, xb2 = 0.0, r, 0.0, r
    (lk, lo), (rk, ro) = case["left"], case["right"]
    if lk == "A": xa1 -= lo
    if lk == "B": xb1 -= lo
    if rk == "A": xa2 += ro
    if rk == "B": xb2 += ro
    yA1, yA2, yB1, yB2 = 0.0, wA, wA + s, wA + s + wB
    conds = {"A": [([xa1, yA1, z0], [xa2, yA2, z0 + t], m)], "B": [([xb1, yB1, z0], [xb2, yB2, z0 + t], m)]}
    x1, x2 = min(xa1, xb1), max(xa2, xb2)
    X1, X2, Y1, Y2 = x1 - G.MARGIN, x2 + G.MARGIN, yA1 - G.MARGIN, yB2 + G.MARGIN
    h = z0 - G.SUB_Z[1]; gr = h + 0.2
    conds["SUB"] = G.graded_slab((X1, Y1), (X2, Y2), *G.SUB_Z, (x1 - gr, yA1 - gr, x2 + gr, yB2 + gr),
                                 max(2 * m, h / 3), max(8 * m, h))
    window = ([X1, Y1, G.SUB_Z[0]], [X2, Y2, G.MEDIA[-1][2]])
    return window, conds


def settings(args):
    return types.SimpleNamespace(mesh=args.mesh, diel_mesh=args.diel_mesh, margin=args.margin, depth=args.depth,
                                 tol=args.tol, uniform=None)


def key(cid, case, args):
    st = settings(args)
    blob = json.dumps([GROUP, case, st.mesh, st.diel_mesh, st.margin, st.depth, st.tol, G.MEDIA, G.LAYERS, G.SUB_Z,
                       G.MARGIN], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def run_one(task):
    cid, case, args = task
    import Fc_Cap3d
    st = settings(args)
    window, conds = build(case, st.mesh)
    t0 = time.time()
    p, names, nrect = Fc_Cap3d.build_geometry(window, G.MEDIA, conds, st, cid)
    C = np.array(p.solve()) * 1e-6 * 1e15
    fn = [n.split("%")[0] for n in p.conductors()]
    iA = fn.index("A")
    row = {n: float(-C[iA, j]) for j, n in enumerate(fn) if j != iA}
    return dict(case=cid, key=key(cid, case, args), AB=row["B"], rowA=row, rects=nrect, sec=time.time() - t0)


def write_table(cases, res, args, path):
    """Per end, as an equivalent length in um (multiply by the pair's per-um value): rows O = how far the wire that
    continues runs on past the end (0 = both stop), columns R = facing stretch length.  One block per layer and
    spacing."""
    got = {cid: res[key(cid, c, args)]["AB"] for cid, c in cases.items() if key(cid, c, args) in res}
    out = ["# Same-layer facing stretches: extra coupling at each END of a stretch, as an equivalent length (um).",
           "# pex adds  e(layer, spacing, O, R) * (its per-um value for the pair)  at each real end of a stretch.",
           "#   O = how far the wire that keeps going runs on past the end (0 = both wires stop there), um",
           "#   R = length of the facing stretch, um",
           f"# From End_Study.py (FastCap2, two min-width wires over the substrate, {G.STACK.NAME} stack):",
           "#   per end = (C - c*r) / 2 / c, c = per-um value from r = 1.5 / 3 um (as the captable).",
           "# Between rows / columns / spacings pex interpolates linearly; outside it uses the nearest row / column.",
           ""]
    n = 0
    for lay in sorted({c["layer"] for c in cases.values()}, key=LAYERS.index):
        for s in spacings(lay):
            base = f"{GROUP}/{lay}/s{s:g}"
            c1, c2 = got.get(f"{base}/stop|stop/r1.5"), got.get(f"{base}/stop|stop/r3")
            if c1 is None or c2 is None:
                sys.exit(f"missing per-um cases for {base}: solve everything first")
            c = (c2 - c1) / 1.5
            out.append(f"ENDTABLE {lay} SPACING {s:g}    # c = {c:.6f} fF/um")
            out.append("  R      " + " ".join(f"{r:>9g}" for r in R_OVER))
            for o, nm in [(0.0, "stop|stop")] + [(o, f"A+{o:g}|A+{o:g}") for o in OVERS]:
                vals = []
                for r in R_OVER:
                    v = got.get(f"{base}/{nm}/r{r:g}")
                    if v is None:
                        sys.exit(f"missing case {base}/{nm}/r{r:g}: solve everything first")
                    vals.append((v - c * r) / 2 / c)
                out.append(f"  O {o:<5g}" + " ".join(f"{v:>9.5f}" for v in vals))
                n += 1
            out.append("END")
            out.append("")
    open(path, "w").write("\n".join(out))
    print(f"wrote {path} ({n} rows)")


def summary(cases, res, args):
    out = []
    P = out.append
    got = {cid: res[key(cid, c, args)]["AB"] for cid, c in cases.items() if key(cid, c, args) in res}
    P(f"END study: {len(got)} of {len(cases)} cases solved.  c = per-um value from stop|stop r=1.5/3 (as the captable).")
    P("Per end = (C_AB - c*r)/2 in fF, and as an equivalent length (per end / c, um).  pex today adds 0 per end.")
    P("'pex today / FastCap2' = c*r / C_AB (what pex gives now, with no end term).")
    for lay in sorted({c["layer"] for c in cases.values()}, key=LAYERS.index):
        P(f"\n===== {lay}  (min width {G.LAYERS[lay]['w']}, min spacing {G.LAYERS[lay]['s']})")
        for s in spacings(lay):
            base = f"{GROUP}/{lay}/s{s:g}"
            c1, c2 = got.get(f"{base}/stop|stop/r1.5"), got.get(f"{base}/stop|stop/r3")
            if c1 is None or c2 is None:
                continue
            c = (c2 - c1) / 1.5
            P(f"  s {s:<6g} c = {c:.5f} fF/um")
            hdr = "    end type        " + "".join(f"   r={r:<5g}" for r in R_STOP) + "    (per end, um equivalent)"
            P(hdr)
            names = ["stop|stop"] + [f"A+{o:g}|A+{o:g}" for o in OVERS]
            for nm in names:
                cells = []
                for r in R_STOP:
                    v = got.get(f"{base}/{nm}/r{r:g}")
                    cells.append(f"   {((v - c * r) / 2) / c:7.3f}" if v is not None else "          ")
                P(f"    {nm:<16}" + "".join(cells))
            # pex today (no end term) / FastCap2 on short stretches
            line = []
            for nm in ("stop|stop", "A+1|A+1", "A+4|A+4"):
                for r in (0.15, 0.3):
                    v = got.get(f"{base}/{nm}/r{r:g}")
                    if v:
                        line.append(f"{nm} r{r:g}: {c * r / v:.2f}")
            P("    pex today / FastCap2: " + ",  ".join(line))
            # checks: do the ends add?
            for r in R_CHECK:
                e_stop = got.get(f"{base}/stop|stop/r{r:g}"); e_a1 = got.get(f"{base}/A+1|A+1/r{r:g}")
                mix, stg = got.get(f"{base}/stop|A+1/r{r:g}"), got.get(f"{base}/A+1|B+1/r{r:g}")
                if None in (e_stop, e_a1, mix, stg):
                    continue
                pred = (e_stop + e_a1) / 2           # one end of each kind
                P(f"    check r={r:g}: stop|A+1 FastCap2 {mix:.5f} vs ends added {pred:.5f} ({100 * (pred / mix - 1):+.1f}%);"
                  f"  staggered A+1|B+1 {stg:.5f} vs A+1|A+1 {e_a1:.5f} ({100 * (e_a1 / stg - 1):+.1f}%)")
            w1, w2 = got.get(f"{base}/wide stop|stop/r1.5"), got.get(f"{base}/wide stop|stop/r3")
            if w1 is not None and w2 is not None:
                cw = (w2 - w1) / 1.5
                cells = []
                for r in R_CHECK:
                    v = got.get(f"{base}/wide A+1|A+1/r{r:g}")
                    if v is not None:
                        cells.append(f"r={r:g}: {((v - cw * r) / 2) / cw:.3f} um (min width {((got.get(f'{base}/A+1|A+1/r{r:g}', 0) - c * r) / 2) / c:.3f})")
                P(f"    wide A (2x): c = {cw:.5f};  A+1 per end " + ",  ".join(cells))
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", default=",".join(LAYERS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--write", default=None, help="write the end table pex reads")
    # Captable_Gen.py's solver settings (keep them, so c matches the captable)
    ap.add_argument("--mesh", type=float, default=0.08); ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--margin", type=float, default=1.0); ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()
    lays = [l for l in args.layers.split(",") if l]
    cases = make_cases(lays)
    if args.list:
        for lay in lays:
            n = sum(1 for c in cases.values() if c["layer"] == lay)
            print(f"{lay:<5} spacings {spacings(lay)}  {n} cases")
        print(f"{len(cases)} cases = {len(cases)} solves"); sys.exit()
    res = G.load(args.out)
    if args.write:
        write_table(cases, res, args, args.write)
        sys.exit()
    if args.summary:
        txt = summary(cases, res, args)
        print(txt)
        open(G.Stack.result_path("End_Study_Summary.txt", HERE), "w").write(txt + "\n")
        sys.exit()
    tasks = [(cid, c, args) for cid, c in cases.items() if key(cid, c, args) not in res]
    tasks = G.Stack.pending(tasks, lambda t: t[0])
    tasks.sort(key=lambda t: t[1]["r"] + sum(o for _, o in (t[1]["left"], t[1]["right"])), reverse=True)
    print(f"{len(cases)} cases, {len(tasks)} solves to run, {args.jobs} at a time -> {args.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, args.jobs)) as ex:
        futs = [ex.submit(run_one, tk) for tk in tasks]
        for n, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            with open(args.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  [{n}/{len(tasks)}] {r['case']:<40} C_AB={r['AB']:.5f} fF  {r['sec']:.0f} s"
                  f"   ({time.time() - t0:.0f} s elapsed)", flush=True)