#!/usr/bin/env python3
"""Isolated wires with a big substrate plate (Dec 31): the isolated anchor of the ground model (CS, CC) for Ground_V3_Fit.py --big-box.

Why: Ground_Density_Study.py solves every case with the substrate plate and dielectric box at half size max(6, h + 4) + 4 um.
For an isolated wire part of its field passes the plate's edge and is lost, so its "sub" is low against a real chip (and
fsv, which has an infinite substrate): Sky130 ITF stack, min-width wires, study box vs half 24 um: li1 +3.4-3.6%, met1
+5.1-5.4%, met2 +6.8-6.9%, met3 +7.2-8.4%; with half 24 um FastCap2 is within 2.5% of fsv.  The shielding factor S stays
fitted on the density / gap studies (a ratio to their own isolated wire, all at the same box), only CS and CC come from here.

Cases: the density study's isolated wires (each GROUND_LAYERS layer, L = 1 and 3 um, nothing around), same geometry, mesh
and solver as Ground_Density_Study.run_one, with the plate and box at half --half (default 24 um) + 4 um.

    python3 Ground/Ground_Iso_Big.py --jobs 4      # 8 solves on Sky130 (10-40 s, < 2 GB each); results Results/<stack>/Ground_Iso_Big.jsonl
    python3 Ground/Ground_V3_Fit.py --big-box --write ../SAM_PEX/Tables/Sky130/Ground_V3_Sky130.cfg
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, os, sys, time
import concurrent.futures as cf
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import Captable_Gen as G
import Ground_Density_Study as D

OUT = G.Stack.result_path("Ground_Iso_Big.jsonl", HERE)
LENS = (1.0, 3.0)


def solve(task):
    c, a, half = task
    orig = D.case_geometry
    D.case_geometry = lambda cc: (lambda t, e, h: (t, e, half))(*orig(cc))   # same wire, nothing around, bigger plate / box
    try:
        r = D.run_one((c, a))
    finally:
        D.case_geometry = orig
    r["half"] = half
    r["key"] = hashlib.sha1(json.dumps([r["key"], half]).encode()).hexdigest()[:16]
    return r


def load(path=OUT):
    """{(layer, L): sub} of the isolated wires solved here (for Ground_V3_Fit.py --big-box)"""
    out = {}
    for l in open(path):
        if l.strip():
            r = json.loads(l); out[(r["layer"], r["len"])] = r["sub"]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--half", type=float, default=24.0, help="half size of the substrate plate and box, um (plus 4 um)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--mesh", type=float, default=0.3); ap.add_argument("--env-mesh", type=float, default=0.3)
    ap.add_argument("--diel-mesh", type=float, default=1.0); ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--tol", type=float, default=1e-3); ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    cases = [dict(layer=lay, len=L, rs=0.0, rb=0.0, ra=0.0, seed=1) for lay in G.STACK.GROUND_LAYERS for L in LENS]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["case"] for l in open(a.out) if l.strip() and json.loads(l).get("half") == a.half}
    todo = [c for c in cases if D.name(c) not in done]
    print(f"{len(cases)} isolated wires, {len(todo)} solves to run (plate / box half {a.half:g} + 4 um), {a.jobs} at a time -> {a.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        for k, f in enumerate(cf.as_completed([ex.submit(solve, (c, a, a.half)) for c in todo]), 1):
            r = f.result()
            with open(a.out, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(f"  [{k}/{len(todo)}] {r['case']}: sub {r['sub']:.5f} fF, self {r['self']:.5f} fF  ({r['sec']:.0f} s, total {time.time() - t0:.0f} s)", flush=True)
    print("solved", len(load(a.out)), "isolated wires")