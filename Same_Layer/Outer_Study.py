#!/usr/bin/env python3
"""Same-layer pairs with metal on the wires' OUTER sides: the SAMELAYER_OUTER table (Dec 30).

The captable (Captable_Gen) is solved on two wires A and B with nothing else on their layer.  In a bus, a wire
beyond A (on the side away from B) or beyond B takes part of the field that would otherwise reach the other wire of
the pair, so C_AB is lower than the table says (fsv, Sky130 ITF stack, met1 minimum wires: one wire at minimum gap
beside A -7% at minimum spacing, -15% at 4x; a clean 5-wire bus came out +12.5% per adjacent pair in pex).  Metal on
the layer just below / above takes most of that effect away (met1: none 0.929, plane below 0.960, above 0.971,
both 0.996).

Cases (minimum width for every wire, the captable's lengths, solver and settings, from Captable_Gen):
  OUT/<layer>/s<k>/open          A and B at spacing k x min spacing, nothing else          (k = 1, 2, 4)
  OUT/<layer>/s<k>/g<m>          + one wire beside A at gap m x min spacing on A's outer side (m = 1, 2, 4, 8)
  OUT/<layer>/s<k>/both          + one wire beside A and one beside B, both at minimum gap  (a check of fA x fB)
  OUT/<layer>/s<k>/<P>/open, .../<P>/g1   the same under a solid plane of the next layer: P = BELOW, ABOVE (k = 1, 4)
Each value is per um, from the two lengths (the ends cancel); the factor is the ratio to the case without the
outer wire.

Table (--write):  OUTER <layer>, KBELOW <k>, KABOVE <k>, rows <s / min spacing> <g / min spacing> <factor>, END.
KBELOW / KABOVE: the share of the reduction (1 - factor) that a plane below / above takes away, mean over k = 1, 4.
pex (Outer.cpp, SAMELAYER_OUTER ON) applies it per wire of every facing pair.

    python3 Same_Layer/Outer_Study.py --list
    python3 Same_Layer/Outer_Study.py --jobs 8           # solve (Calibrate.py runs it after the captable)
    python3 Same_Layer/Outer_Study.py --summary
    python3 Same_Layer/Outer_Study.py --write Outer_X.cfg
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer")]
import argparse, hashlib, json, sys, time
import concurrent.futures as cf
import numpy as np

import Captable_Gen as CG
import Stack

HERE = _os.path.dirname(_os.path.abspath(__file__))
SPACING_MULTS = (1, 2, 4)
GAP_MULTS = (1, 2, 4, 8)
PLANE_SPACING_MULTS = (1, 4)


def make_cases(layers):
    C = {}
    for lay in layers:
        smin = CG.LAYERS[lay]["s"]
        states = CG.states_for(lay)
        for k in SPACING_MULTS:
            base = dict(layer=lay, w=CG.LAYERS[lay]["w"], s=round(k * smin, 6), state="NONE", k=k)
            C[f"OUT/{lay}/s{k}/open"] = dict(base, outerA=None, outerB=None)
            for m in GAP_MULTS:
                C[f"OUT/{lay}/s{k}/g{m}"] = dict(base, outerA=round(m * smin, 6), outerB=None)
            C[f"OUT/{lay}/s{k}/both"] = dict(base, outerA=smin, outerB=smin)
        for k in PLANE_SPACING_MULTS:
            for P in ("BELOW", "ABOVE"):
                if P not in states:
                    continue
                base = dict(layer=lay, w=CG.LAYERS[lay]["w"], s=round(k * smin, 6), state=P, k=k)
                C[f"OUT/{lay}/s{k}/{P}/open"] = dict(base, outerA=None, outerB=None)
                C[f"OUT/{lay}/s{k}/{P}/g1"] = dict(base, outerA=smin, outerB=None)
    return C


def build(case, L, mesh):
    """Captable_Gen's geometry (A, B, substrate, planes for the state) plus the outer wires; the planes and the
    substrate are widened so they reach MARGIN past the outermost wire, as they do past A and B there."""
    lay = CG.LAYERS[case["layer"]]
    w, s, z0, t = case["w"], case["s"], lay["z"], lay["t"]
    m = min(mesh, min(w, t) / 2)
    yA1, yA2, yB1, yB2 = 0.0, w, w + s, w + s + w
    conds = {"A": [([0, yA1, z0], [L, yA2, z0 + t], m)], "B": [([0, yB1, z0], [L, yB2, z0 + t], m)]}
    ylo, yhi = yA1, yB2
    if case.get("outerA") is not None:
        g = case["outerA"]
        conds["C"] = [([0, yA1 - g - w, z0], [L, yA1 - g, z0 + t], m)]
        ylo = yA1 - g - w
    if case.get("outerB") is not None:
        g = case["outerB"]
        conds["D"] = [([0, yB2 + g, z0], [L, yB2 + g + w, z0 + t], m)]
        yhi = yB2 + g + w
    X1, X2, Y1, Y2 = -CG.MARGIN, L + CG.MARGIN, ylo - CG.MARGIN, yhi + CG.MARGIN

    def plane(z1, z2):
        h = z1 - (z0 + t) if z1 >= z0 + t else z0 - z2
        gr = h + 0.2
        return CG.graded_slab((X1, Y1), (X2, Y2), z1, z2, (-gr, ylo - gr, L + gr, yhi + gr),
                              max(2 * m, h / 3), max(8 * m, h))
    conds["SUB"] = plane(*CG.SUB_Z)
    env = []
    i = CG.ORDER.index(case["layer"])
    if case["state"] in ("BELOW", "BOTH"):
        b = CG.LAYERS[CG.ORDER[i - 1]]
        env += plane(b["z"], b["z"] + b["t"])
    if case["state"] in ("ABOVE", "BOTH"):
        u = CG.LAYERS[CG.ORDER[i + 1]]
        env += plane(u["z"], u["z"] + u["t"])
    if env:
        conds["ENV"] = env
    window = ([X1, Y1, CG.SUB_Z[0]], [X2, Y2, CG.MEDIA[-1][2]])
    return window, conds


def key(cid, case, L, args):
    st = CG.settings(args, case)
    blob = json.dumps(["outer-v1", case, round(L, 6), st.mesh, st.diel_mesh, st.margin, st.depth, st.tol, CG.MEDIA,
                       CG.LAYERS, CG.SUB_Z, CG.MARGIN, getattr(CG.MEDIA, "coats", None)], sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def run_one(task):
    cid, case, L, args = task
    import Fc_Cap3d
    st = CG.settings(args, case)
    window, conds = build(case, L, st.mesh)
    t0 = time.time()
    p, names, nrect = Fc_Cap3d.build_geometry(window, CG.MEDIA, conds, st, cid)
    C = np.array(p.solve()) * 1e-6 * 1e15
    fn = [n.split("%")[0] for n in p.conductors()]
    iA = fn.index("A")
    row = {n: float(-C[iA, j]) for j, n in enumerate(fn) if j != iA}
    return dict(case=cid, L=L, key=key(cid, case, L, args), AB=row["B"], rowA=row, rects=nrect,
                sec=time.time() - t0)


def per_um(cases, res, args):
    out = {}
    for cid, c in cases.items():
        L1, L2 = CG.lengths(args, c)
        r1, r2 = res.get(key(cid, c, L1, args)), res.get(key(cid, c, L2, args))
        if r1 and r2:
            out[cid] = (r2["AB"] - r1["AB"]) / (L2 - L1)
    return out


def factors(cases, res, args, layers):
    """{layer: dict(grid {(k, m): f}, both {k: (measured, product)}, kbelow, kabove)} from what is solved"""
    pu = per_um(cases, res, args)
    out = {}
    for lay in layers:
        d = dict(grid={}, both={}, kbelow=None, kabove=None)
        for k in SPACING_MULTS:
            o = pu.get(f"OUT/{lay}/s{k}/open")
            if not o:
                continue
            for m in GAP_MULTS:
                v = pu.get(f"OUT/{lay}/s{k}/g{m}")
                if v is not None:
                    d["grid"][(k, m)] = v / o
            b = pu.get(f"OUT/{lay}/s{k}/both")
            if b is not None and (k, 1) in d["grid"]:
                d["both"][k] = (b / o, d["grid"][(k, 1)] ** 2)
        for P, name in (("BELOW", "kbelow"), ("ABOVE", "kabove")):
            ks = []
            for k in PLANE_SPACING_MULTS:
                o, g1 = pu.get(f"OUT/{lay}/s{k}/{P}/open"), pu.get(f"OUT/{lay}/s{k}/{P}/g1")
                f_none = d["grid"].get((k, 1))
                if o and g1 is not None and f_none is not None and f_none < 1:
                    ks.append(1 - (1 - g1 / o) / (1 - f_none))
            if ks:
                d[name] = min(1.0, max(0.0, sum(ks) / len(ks)))
        out[lay] = d
    return out


def summary(cases, res, args, layers):
    F = factors(cases, res, args, layers)
    n = len(per_um(cases, res, args))
    print(f"solved {n} of {len(cases)} cases.  factor = C_AB with an outer wire beside A / C_AB without")
    for lay in layers:
        d = F[lay]
        print(f"\n  {lay}   (spacing and gap in minimum spacings)")
        print("    s \\ g " + "".join(f"{m:>8}" for m in GAP_MULTS) + "     both sides (measured / fA x fB)")
        for k in SPACING_MULTS:
            cells = "".join(f"{d['grid'][(k, m)]:8.4f}" if (k, m) in d["grid"] else f"{'-':>8}" for m in GAP_MULTS)
            b = d["both"].get(k)
            print(f"    {k:<6}" + cells + (f"     {b[0]:.4f} / {b[1]:.4f}" if b else ""))
        print(f"    KBELOW {d['kbelow'] if d['kbelow'] is None else round(d['kbelow'], 3)}   "
              f"KABOVE {d['kabove'] if d['kabove'] is None else round(d['kabove'], 3)}")


def write(cases, res, args, layers, path):
    F = factors(cases, res, args, layers)
    L = [f"# SAMPEX same-layer outer-side factors (SAMELAYER_OUTER_FILE) for the {CG.STACK.NAME} stack.",
         "# Written by Cap_Table_Generator/Same_Layer/Outer_Study.py from FastCap2 solves (the captable's solver,",
         "# lengths and settings; minimum-width wires).  factor = C_AB with one wire beside A at outer gap g / C_AB",
         "# with nothing beside.  Rows: <s / min spacing> <g / min spacing> <factor>.",
         "# KBELOW / KABOVE: share of the reduction a solid plane on the layer below / above removes.", ""]
    missing = []
    for lay in layers:
        d = F[lay]
        need = [(k, m) for k in SPACING_MULTS for m in GAP_MULTS]
        if any(km not in d["grid"] for km in need):
            missing.append(f"{lay}: {sum(km in d['grid'] for km in need)}/{len(need)} grid points")
            continue
        L.append(f"OUTER {lay}")
        L.append(f"  KBELOW {0.0 if d['kbelow'] is None else d['kbelow']:.3f}"
                 + ("    # no layer below in the stack's captable states" if d["kbelow"] is None else ""))
        L.append(f"  KABOVE {0.0 if d['kabove'] is None else d['kabove']:.3f}"
                 + ("    # no layer above in the stack's captable states" if d["kabove"] is None else ""))
        for k in SPACING_MULTS:
            for m in GAP_MULTS:
                f = min(1.0, d["grid"][(k, m)])       # a factor solved a hair above 1 (solver noise) is written as 1
                L.append(f"  {k} {m} {f:.4f}")
        b = d["both"]
        if b:
            L.append("  # both sides at minimum gap, measured / product of the one-side factors: "
                     + ", ".join(f"s{k} {v[0]:.4f} / {v[1]:.4f}" for k, v in sorted(b.items())))
        L.append("END")
    if missing:
        print("incomplete: " + "; ".join(missing) + " (those layers left out of the table)")
    open(path, "w").write("\n".join(L) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", default=",".join(CG.DEFAULT_LAYERS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--mesh", type=float, default=0.08)
    ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--write", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.out = args.out or Stack.result_path("Outer_Study_Smoke.jsonl" if args.smoke else "Outer_Study.jsonl", HERE)
    layers = [l.strip() for l in args.layers.split(",") if l.strip()]
    bad = [l for l in layers if l not in CG.LAYERS]
    if bad:
        ap.error(f"unknown layer(s) {bad}")
    cases = make_cases(layers)
    if args.list:
        for lay in layers:
            print(f"{lay:<5} {sum(1 for c in cases.values() if c['layer'] == lay)} cases")
        print(f"{len(cases)} cases, {2 * len(cases)} solves")
        sys.exit()
    res = CG.load(args.out)
    if args.summary:
        summary(cases, res, args, layers); sys.exit()
    if args.write:
        write(cases, res, args, layers, args.write); sys.exit()
    tasks = [(cid, c, L, args) for cid, c in cases.items() for L in CG.lengths(args, c)
             if key(cid, c, L, args) not in res]
    tasks = Stack.pending(tasks, lambda t: t[0])
    tasks.sort(key=lambda t: (t[1]["state"] != "NONE", t[2]), reverse=True)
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
    summary(cases, CG.load(args.out), args, layers)