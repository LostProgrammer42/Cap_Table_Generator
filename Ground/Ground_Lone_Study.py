#!/usr/bin/env python3
"""Lone wires over width and length, big substrate plate (V2+, Jan 1): the isolated value of the ground model.

Why: pex's isolated ground is CA area + CS outline + CC corners, with CS and CC from two minimum-width wires per layer (L = 1 and
3 um).  Against fsv on the Sky130 stack that is right near those wires only: 2x wide wires come out 6-8% low, 4x wide 9-12% low,
30 um long minimum-width wires 5-23% high.  Port stubs (met2, 0.28 x 4 um) are ~7% low because of it.

Cases: every layer (met4 and met5 too), widths 1x / 2x / 4x / 8x the minimum (met5 1x / 2x), lengths 0.5 .. 16 um, L >= width; nothing
around.  Same build and solver as Ground_Iso_Big.py; the plate and box end --half (24) um past the wire's ends.

    python3 Ground/Ground_Lone_Study.py --list
    python3 Ground/Ground_Lone_Study.py --jobs 4        # resumable: Results/<stack>/Ground_Lone_Study.jsonl
    python3 Ground/Ground_Lone_Study.py --summary       # C against the present formula
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, os, time, types
import concurrent.futures as cf
import numpy as np
import Captable_Gen as G
import Fc_Cap3d as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = G.Stack.result_path("Ground_Lone_Study.jsonl", HERE)
WMULT, LENS = (1, 2, 4, 8), (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def make_cases(layers):
    out = []
    for lay in layers:
        w0 = G.LAYERS[lay]["w"]
        for m in (WMULT if w0 < 1 else WMULT[:2]):
            for L in LENS:
                if L >= w0 * m - 1e-9:
                    out.append(dict(layer=lay, w=round(w0 * m, 4), len=L))
    return out


name = lambda c: f"{c['layer']}/w{c['w']:g}/L{c['len']:g}"


def key(c, a):
    return hashlib.sha1(json.dumps(["LONE1", c, a.half, a.mesh, a.diel_mesh, a.margin, a.tol, a.long_mesh, G.MEDIA, G.LAYERS, G.SUB_Z], sort_keys=True).encode()).hexdigest()[:16]


def solve(task):
    """one wire; FastCap2 sometimes returns garbage on the largest plates without an error: then substrate and self capacitance
    (equal for a lone wire) disagree -> solved again with a smaller plate margin (4 um less moves C by ~0.2%)"""
    c, a = task
    for half in (a.half, a.half - 4, a.half - 8):
        r = solve_once(c, a, half)
        if r["sub"] > 0 and abs(r["sub"] / r["self"] - 1) < 0.1:
            return r
    raise RuntimeError(f"{name(c)}: no consistent solve (sub {r['sub']:.4f}, self {r['self']:.4f} fF)")


def solve_once(c, a, half):
    t0 = time.time()
    lay, w, L = c["layer"], c["w"], c["len"]
    z1, z2 = G.LAYERS[lay]["z"], G.LAYERS[lay]["z"] + G.LAYERS[lay]["t"]
    fine = min(a.mesh, G.LAYERS[lay]["w"] / 2)
    conds = {}
    if L > 4:                       # fine panels near the ends, longer ones in the middle
        e = 1.0
        conds["T"] = [([-L / 2, -w / 2, z1], [-L / 2 + e, w / 2, z2], fine), ([-L / 2 + e, -w / 2, z1], [L / 2 - e, w / 2, z2], max(fine, a.long_mesh)),
                      ([L / 2 - e, -w / 2, z1], [L / 2, w / 2, z2], fine)]
    else:
        conds["T"] = [([-L / 2, -w / 2, z1], [L / 2, w / 2, z2], fine)]
    P, h = L / 2 + half + 4.0, z1 - G.SUB_Z[1]
    conds["GND"] = G.graded_slab((-P, -P), (P, P), *G.SUB_Z, (-L / 2 - h - 1, -w / 2 - h - 1, L / 2 + h + 1, w / 2 + h + 1), max(0.3, h / 3), 2.0)
    window = ([-P, -P, G.SUB_Z[0]], [P, P, G.MEDIA[-1][2]])
    st = types.SimpleNamespace(mesh=a.mesh, diel_mesh=a.diel_mesh, margin=a.margin, depth=None, tol=a.tol, uniform=None)
    p, _, nrect = F.build_geometry(window, G.MEDIA, conds, st, name(c).replace("/", "_"))
    M = np.array(p.solve()) * 1e-6 * 1e15
    fn = [x.split("%")[0] for x in p.conductors()]
    i, g = fn.index("T"), fn.index("GND")
    return dict(case=name(c), key=key(c, a), **c, sub=float(-M[i][g]), self=float(M[i][i]), rects=nrect, half=half, sec=time.time() - t0)


def load(path=OUT):
    """{key: row}"""
    return {r["key"]: r for r in map(json.loads, (l for l in open(path) if l.strip()))} if os.path.exists(path) else {}


def lone_rows(path=OUT):
    """{layer: ["LONE <width> <length> <fF>", ...]} for the ground file (GROUND_LONE in pex)"""
    out = {}
    for r in sorted(load(path).values(), key=lambda r: (r["layer"], r["w"], r["len"])):
        out.setdefault(r["layer"], []).append(f"LONE {r['w']:g} {r['len']:g} {r['sub']:.6f}")
    return out


def write(path, ground_file):
    """a copy of a GROUND_V3_FILE with this study's LONE rows in each layer's block (earlier LONE rows replaced)"""
    rows, out, lay = lone_rows(), [], None
    for l in open(ground_file).read().splitlines():
        if l.startswith("LONE "):
            continue
        if l.startswith("GROUNDV3 "):
            lay = l.split()[1]
        if l.strip() == "END":
            out += rows.get(lay, [])
        out.append(l)
    open(path, "w").write("\n".join(out) + "\n")
    print(f"wrote {path}: {sum(map(len, rows.values()))} LONE rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", default=",".join(G.LAYERS)); ap.add_argument("--only", default=None, help="only cases whose name contains this (comma: any of)")
    ap.add_argument("--half", type=float, default=24.0); ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--mesh", type=float, default=0.3); ap.add_argument("--long-mesh", type=float, default=0.3); ap.add_argument("--diel-mesh", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=1.0); ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--out", default=OUT); ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--add-to", default=None, metavar="GROUND_V3_FILE", help="put the LONE rows into this pex ground file (in place, or to --write)")
    ap.add_argument("--write", default=None, help="with --add-to: write here instead of in place")
    a = ap.parse_args()
    if a.add_to:
        write(a.write or a.add_to, a.add_to); raise SystemExit
    cases = make_cases(a.layers.split(","))
    if a.only:
        cases = [c for c in cases if any(o in name(c) + "/" for o in a.only.split(","))]
    done = load(a.out); todo = [c for c in cases if key(c, a) not in done]
    if a.list or a.summary:
        print(f"{len(cases)} cases, {len(todo)} left")
        if a.summary:
            for c in cases:
                r = done.get(key(c, a))
                if r: print(f"{name(c):<18} {r['sub']:.4f} fF  {r['sec']:.0f} s")
        raise SystemExit
    print(f"{len(cases)} lone wires, {len(todo)} solves to run, {a.jobs} at a time -> {a.out}", flush=True)
    todo.sort(key=lambda c: c["len"] * c["w"])      # small ones first: a big one that runs out of memory does not hold them up
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        for k, f in enumerate(cf.as_completed([ex.submit(solve, (c, a)) for c in todo]), 1):
            r = f.result()
            with open(a.out, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(f"  [{k}/{len(todo)}] {r['case']:<18} sub {r['sub']:.5f} self {r['self']:.5f} fF  ({r['sec']:.0f} s, total {time.time() - t0:.0f} s)", flush=True)
