#!/usr/bin/env python3
"""Length test: does per-um coupling c from short wires match c from long wires, with the substrate below?

Two li1 wires (SKY130 min width 0.17, min space 0.17, thickness 0.10) with the substrate as a grounded plane
0.9361 um below them (li1's SKY130 height).  For each length L, one FastCap2 solve gives the total A-B coupling
C(L).  Then for every pair of lengths (L1, L2):
    c     = (C(L2) - C(L1)) / (L2 - L1)        per-um coupling (the two ends cancel)
    C_end = (C(L1) - c * L1) / 2                what one end adds (negative = the end loses coupling)
If c from (1.5, 3) matches c from (4, 8) within ~1%, short wires are safe for the study (much faster).

Uses the graded ground plane (fine panels only under the wires) and partitioning depth 3 (the accurate setting).

    python3 Length_Test.py 1.5 3 4 8                # one process, lengths solved one after another
    python3 Length_Test.py 8 &  python3 Length_Test.py 1.5 3 4 &   # two terminals = two cores
    python3 Length_Test.py --summary                 # print c and C_end from everything solved so far
Each solve is appended to Length_Test.jsonl, so separate runs (and cores) all add to one result file.
Times seen here: 1.5 um 14 s, 3 um 197 s, 4 and 8 um > 8 and > 12 min (stopped).
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import json, os, sys, time, itertools

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Length_Test.jsonl")
W, T, S, H = 0.17, 0.10, 0.17, 0.9361         # li1: width, thickness, spacing, height above the substrate (um)
MESH, MARGIN, DEPTH, EPS_R = 0.05, 2.0, 3, 3.9


def solve_length(L):
    from Fc_Helpers import box_surface, plate_surface, solve
    grow = H + 0.2                             # fine plane panels under the wires, plus about the plane distance
    surfaces = [box_surface("A", 0, 0, 0, L, W, T, max_dim=MESH),
                box_surface("B", 0, W + S, 0, L, 2 * W + S, T, max_dim=MESH),
                plate_surface("GND", -MARGIN, -MARGIN, L + MARGIN, 2 * W + S + MARGIN, -H,
                              max_dim=max(2 * MESH, H / 3), fine_box=(-grow, -grow, L + grow, 2 * W + S + grow),
                              coarse_dim=max(8 * MESH, H))]
    t0 = time.time()
    names, C = solve(surfaces, EPS_R, partitioning_depth=DEPTH)
    return {"L": L, "AB": float(-C[0, 1]), "sec": time.time() - t0}


def summary():
    if not os.path.exists(OUT):
        sys.exit("no results yet")
    res = {}
    for line in open(OUT):
        r = json.loads(line); res[r["L"]] = r
    Ls = sorted(res)
    print("L (um)   C(L) fF    solve time")
    for L in Ls:
        print(f"{L:6g}   {res[L]['AB']:.5f}   {res[L]['sec']:7.0f} s")
    print("\n(L1, L2)    c fF/um    C_end fF    C_end as length")
    for a, b in itertools.combinations(Ls, 2):
        c = (res[b]["AB"] - res[a]["AB"]) / (b - a)
        ce = (res[a]["AB"] - c * a) / 2
        print(f"({a:g}, {b:g})   {c:.5f}    {ce:+.5f}    {ce / c:+.3f} um")


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summary(); sys.exit()
    for L in (float(x) for x in sys.argv[1:]):
        r = solve_length(L)
        with open(OUT, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"L={L:g} um: C(A,B) = {r['AB']:.5f} fF  ({r['sec']:.0f} s)", flush=True)
    summary()