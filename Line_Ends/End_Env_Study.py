#!/usr/bin/env python3
"""Ends of same-layer facing stretches IN SURROUNDINGS (new group "ENDENV"; changes no older group, case or table).

Why (Dec 18): the end term from End_Study.py (two wires alone over the substrate) is right on its own cases (pex
within 0.1%), but on CapBench it adds ~10x more than was missing (same-layer coupling +33%, pairs 0.91 -> 1.15x
RWCap).  Real ends have company: metal above / below, a wire on the far side, another shape just past the end
(other net, or the same net after a short break), and staggered ends (each wire sticks out on its own side).
This study measures the end term in each of those, so pex can add only what the surroundings leave.

    cd /home/stavan/PEX_Tool/Cap_Table_Generator
    python3 End_Env_Study.py --list
    python3 End_Env_Study.py --jobs 8           # resumable: End_Env_Study.jsonl
    python3 End_Env_Study.py --summary          # -> also End_Env_Study_Summary.txt (needs End_Study.jsonl too)
    Send back: End_Env_Study.jsonl and End_Env_Study_Summary.txt
Then, in the pex folder:  python3 .../Pex_Vs_Endenv.py --pex ./pex --tech Tables/Tech_Capbench.cfg   (pex vs these cases)

Geometry: End_Study.py's (two min-width wires A, B along x, gap s, facing stretch x = 0..r, CapBench stack,
substrate plate, 2 um margin), plus one surrounding at a time, the same at both ends (so per end = half the extra):
  plane ABOVE / BELOW / BOTH   full metal planes on the layer(s) above / below (as the captable's states)
                               end types: both stop, A+1, A+4 at r 0.3 / 1.2; both stop r 1.5 / 3 for the per-um value
  inline d                     another net C in B's track past each of B's ends, gap d = 1 / 2 / 4 x min spacing,
                               2 um long; end types A+4 (B stops, A goes on) and both stop, r 0.3 / 1.2
  samenet d                    B's own net goes on past a break of d (1 / 2 / 4 x min spacing), 2 um pieces;
                               A+4, r 0.3 / 1.2  (B's pieces also face A: compare with pex, not with a formula)
  farside                      a wire D on B's far side at minimum spacing, running past both ends (4 um);
                               both stop and A+4 at r 0.3 / 1.2; both stop r 1.5 / 3 for the per-um value
  stagger o                    A sticks out o on the left, B o on the right: o = 0.25 / 0.5 / 2 / 4 (o = 1 is in
                               End_Study.py), r 0.3 / 1.2
Spacings: 1x and 2.5x minimum, and 2.0 um.  Layers li1..met4, minimum widths.
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, os, statistics, sys, time, types
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Captable_Gen as G

GROUP = "ENDENV"
LAYERS = G.STACK.END_LAYERS               # stack file END_LAYERS (CapBench: li1 .. met4)
SMULT = [1.0, 2.5]
SABS = G.STACK.HALO                       # the widest spacing: pex's HALO (CapBench 2.0)
RS = [0.3, 1.2]
DMULT = [1.0, 2.0, 4.0]
STAG = [0.25, 0.5, 2.0, 4.0]
PIECE = 2.0          # length of the inline / same-net pieces past the ends
FAR_RUN = 4.0        # the far-side wire runs this far past both ends
OUT = G.Stack.result_path("End_Env_Study.jsonl", HERE)


def spacings(lay):
    m = G.LAYERS[lay]["s"]
    return [round(k * m, 4) for k in SMULT] + [SABS]


def make_cases(layers):
    C = {}
    for lay in layers:
        wm, ms = G.LAYERS[lay]["w"], G.LAYERS[lay]["s"]
        for s in spacings(lay):
            base = f"{GROUP}/{lay}/s{s:g}"

            def add(env, name, r, left, right, **kw):
                C[f"{base}/{env}/{name}/r{r:g}"] = dict(layer=lay, s=s, r=r, left=left, right=right, w=wm, env=env, **kw)
            for st in G.states_for(lay):
                if st == "NONE":
                    continue
                env = f"plane {st}"
                for r in RS:
                    add(env, "stop|stop", r, ("stop", 0), ("stop", 0), state=st)
                    add(env, "A+1|A+1", r, ("A", 1.0), ("A", 1.0), state=st)
                    add(env, "A+4|A+4", r, ("A", 4.0), ("A", 4.0), state=st)
                for r in (1.5, 3.0):
                    add(env, "stop|stop", r, ("stop", 0), ("stop", 0), state=st)
            for k in DMULT:
                d = round(k * ms, 4)
                for r in RS:
                    add(f"inline {k:g}x", "A+4|A+4", r, ("A", 4.0), ("A", 4.0), inline=d)
                    add(f"inline {k:g}x", "stop|stop", r, ("stop", 0), ("stop", 0), inline=d)
                    add(f"samenet {k:g}x", "A+4|A+4", r, ("A", 4.0), ("A", 4.0), samenet=d)
            for r in RS:
                add("farside", "stop|stop", r, ("stop", 0), ("stop", 0), farside=True)
                add("farside", "A+4|A+4", r, ("A", 4.0), ("A", 4.0), farside=True)
            for r in (1.5, 3.0):
                add("farside", "stop|stop", r, ("stop", 0), ("stop", 0), farside=True)
            for o in STAG:
                for r in RS:
                    add(f"stagger", f"A+{o:g}|B+{o:g}", r, ("A", o), ("B", o))
    return C


def build(case, mesh):
    lay = G.LAYERS[case["layer"]]
    s, r, z0, t, w = case["s"], case["r"], lay["z"], lay["t"], case["w"]
    m = min(mesh, min(w, t) / 2)
    xa1, xa2, xb1, xb2 = 0.0, r, 0.0, r
    (lk, lo), (rk, ro) = case["left"], case["right"]
    if lk == "A": xa1 -= lo
    if lk == "B": xb1 -= lo
    if rk == "A": xa2 += ro
    if rk == "B": xb2 += ro
    yA1, yA2, yB1, yB2 = 0.0, w, w + s, w + s + w
    conds = {"A": [([xa1, yA1, z0], [xa2, yA2, z0 + t], m)], "B": [([xb1, yB1, z0], [xb2, yB2, z0 + t], m)]}
    env = []
    x1, x2, y1, y2 = min(xa1, xb1), max(xa2, xb2), yA1, yB2
    if case.get("inline"):
        d = case["inline"]
        conds["C"] = [([xb1 - d - PIECE, yB1, z0], [xb1 - d, yB2, z0 + t], m),
                      ([xb2 + d, yB1, z0], [xb2 + d + PIECE, yB2, z0 + t], m)]
        x1, x2 = min(x1, xb1 - d - PIECE), max(x2, xb2 + d + PIECE)
    if case.get("samenet"):
        d = case["samenet"]
        conds["B"] += [([xb1 - d - PIECE, yB1, z0], [xb1 - d, yB2, z0 + t], m),
                       ([xb2 + d, yB1, z0], [xb2 + d + PIECE, yB2, z0 + t], m)]
        x1, x2 = min(x1, xb1 - d - PIECE), max(x2, xb2 + d + PIECE)
    if case.get("farside"):
        ms = case.get("fargap", lay["s"])     # End_Combo_Study.py: other gaps (default = minimum spacing)
        conds["D"] = [([xb1 - FAR_RUN, yB2 + ms, z0], [xb2 + FAR_RUN, yB2 + ms + w, z0 + t], m)]
        x1, x2, y2 = min(x1, xb1 - FAR_RUN), max(x2, xb2 + FAR_RUN), yB2 + ms + w
    X1, X2, Y1, Y2 = x1 - G.MARGIN, x2 + G.MARGIN, y1 - G.MARGIN, y2 + G.MARGIN

    def plane(z1, z2):
        h = z1 - (z0 + t) if z1 >= z0 + t else z0 - z2
        gr = h + 0.2
        return G.graded_slab((X1, Y1), (X2, Y2), z1, z2, (x1 - gr, y1 - gr, x2 + gr, y2 + gr),
                             max(2 * m, h / 3), max(8 * m, h))
    conds["SUB"] = plane(*G.SUB_Z)
    st = case.get("state")
    i = G.ORDER.index(case["layer"])
    if st in ("BELOW", "BOTH"):
        b = G.LAYERS[G.ORDER[i - 1]]; env += plane(b["z"], b["z"] + b["t"])
    if st in ("ABOVE", "BOTH"):
        u = G.LAYERS[G.ORDER[i + 1]]; env += plane(u["z"], u["z"] + u["t"])
    if env:
        conds["ENV"] = env
    window = ([X1, Y1, G.SUB_Z[0]], [X2, Y2, G.MEDIA[-1][2]])
    return window, conds


def settings(args):
    return types.SimpleNamespace(mesh=args.mesh, diel_mesh=args.diel_mesh, margin=args.margin, depth=args.depth,
                                 tol=args.tol, uniform=None)


def key(cid, case, args):
    st = settings(args)
    blob = json.dumps([GROUP, case, PIECE, FAR_RUN, st.mesh, st.diel_mesh, st.margin, st.depth, st.tol, G.MEDIA,
                       G.LAYERS, G.SUB_Z, G.MARGIN], sort_keys=True)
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


def summary(cases, res, args):
    import End_Study as E
    eres = G.load(G.Stack.result_path("End_Study.jsonl", HERE))
    eargs = argparse.Namespace(mesh=args.mesh, diel_mesh=args.diel_mesh, margin=args.margin, depth=args.depth, tol=args.tol)
    ecases = E.make_cases(E.LAYERS)
    iso = {cid: eres[E.key(cid, c, eargs)]["AB"] for cid, c in ecases.items() if E.key(cid, c, eargs) in eres}
    got = {cid: res[key(cid, c, args)]["AB"] for cid, c in cases.items() if key(cid, c, args) in res}
    out = []
    P = out.append
    P(f"ENDENV study: {len(got)} of {len(cases)} cases solved; End_Study cases found: {len(iso)}.")
    P("per end (um equivalent) = (C - c*r)/2/c, c = the ISOLATED per-um value (what pex uses, CAP_ENV OFF).")
    P("'iso' = the same end alone (End_Study.py); ratio env/iso = how much of the isolated end term survives.")
    P("'C/iso' = FastCap2 C in the surroundings / C of the same pair alone (what pex assumes today with ends on).")
    for lay in sorted({c["layer"] for c in cases.values()}, key=LAYERS.index):
        P(f"\n===== {lay}")
        for s in spacings(lay):
            eb = f"END/{lay}/s{s:g}"
            c1, c2 = iso.get(f"{eb}/stop|stop/r1.5"), iso.get(f"{eb}/stop|stop/r3")
            if c1 is None or c2 is None:
                P(f"  s {s:g}: isolated per-um value missing (End_Study.jsonl)"); continue
            c = (c2 - c1) / 1.5
            P(f"  s {s:<6g} c(isolated) = {c:.5f} fF/um")
            base = f"{GROUP}/{lay}/s{s:g}"
            envs = sorted({cid.split("/")[3] for cid in cases if cid.startswith(base + "/")})
            for env in envs:
                ce1, ce2 = got.get(f"{base}/{env}/stop|stop/r1.5"), got.get(f"{base}/{env}/stop|stop/r3")
                cenv = (ce2 - ce1) / 1.5 if ce1 is not None and ce2 is not None else None
                hdr = f"    {env:12s}" + (f" per-um here {cenv:.5f} ({cenv / c:.2f}x isolated)" if cenv else "")
                P(hdr)
                for nm in sorted({cid.split("/")[4] for cid in cases if cid.startswith(f"{base}/{env}/")}):
                    cells = []
                    for r in RS:
                        v = got.get(f"{base}/{env}/{nm}/r{r:g}")
                        isokey = f"{eb}/{nm}/r{r:g}" if not nm.startswith("A+") or "|A+" in nm else None
                        vi = iso.get(isokey) if isokey else None
                        if nm.startswith("A+") and "|B+" in nm:
                            vi = None
                        if v is None:
                            cells.append(f"r={r:g}: (not solved)"); continue
                        e = (v - c * r) / 2 / c
                        txt = f"r={r:g}: end {e:+.3f} um"
                        if vi is not None and not env.startswith("samenet"):
                            ei = (vi - c * r) / 2 / c
                            txt += f" (iso {ei:+.3f}, C/iso {v / vi:.2f})"
                        elif vi is not None:
                            txt += f" (B has extra pieces: compare with Pex_Vs_Endenv.py, not here)"
                        cells.append(txt)
                    P(f"      {nm:16s} " + ";  ".join(cells))
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", default=",".join(LAYERS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--mesh", type=float, default=0.08); ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--margin", type=float, default=1.0); ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()
    lays = [l for l in args.layers.split(",") if l]
    cases = make_cases(lays)
    if args.list:
        for lay in lays:
            n = sum(1 for c in cases.values() if c["layer"] == lay)
            envs = sorted({cid.split("/")[3] for cid, c in cases.items() if c["layer"] == lay})
            print(f"{lay:<5} spacings {spacings(lay)}  {n} cases  ({', '.join(envs)})")
        print(f"{len(cases)} cases = {len(cases)} solves"); sys.exit()
    res = G.load(args.out)
    if args.summary:
        txt = summary(cases, res, args)
        print(txt)
        open(G.Stack.result_path("End_Env_Study_Summary.txt", HERE), "w").write(txt + "\n")
        sys.exit()
    tasks = [(cid, c, args) for cid, c in cases.items() if key(cid, c, args) not in res]
    tasks = G.Stack.pending(tasks, lambda t: t[0])
    tasks.sort(key=lambda t: ("plane" in t[1]["env"], t[1]["r"]), reverse=True)
    print(f"{len(cases)} cases, {len(tasks)} solves to run, {args.jobs} at a time -> {args.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, args.jobs)) as ex:
        futs = [ex.submit(run_one, tk) for tk in tasks]
        for n, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            with open(args.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  [{n}/{len(tasks)}] {r['case']:<48} C_AB={r['AB']:.5f} fF  {r['sec']:.0f} s"
                  f"   ({time.time() - t0:.0f} s elapsed)", flush=True)