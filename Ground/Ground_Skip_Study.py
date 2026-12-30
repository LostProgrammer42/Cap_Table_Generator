#!/usr/bin/env python3
"""A lone wire's substrate capacitance with metal one or two layers away (research study, Dec 31).

pex's ground model (GroundV3.cpp) lets only metal on the next layer down / up shield a wire's substrate
capacitance.  Third_Layer_Record.py showed a met3 wire over a met1 plane (met2 empty) losing almost all of it
(substrate 0.486 -> 0.033 fF) while coupling 0.778 fF to the plane.  With a skip-layer coupling term (Skip_Layer_Study)
pex must also take that substrate part away, or the totals double count.  This study measures, for a lone wire:
substrate coupling, coupling to the metal, and the total, with that metal one layer away (the case pex's ground model
already has, as a check) and two layers away (the layer between empty).

    python3 Ground/Ground_Skip_Study.py --list
    python3 Ground/Ground_Skip_Study.py --jobs 8          # solve (resumable: Ground_Skip_Study.jsonl)
    python3 Ground/Ground_Skip_Study.py --summary

Geometry: one wire (conductor A) of minimum width on the target layer along x, L um long (L = 1 and 3, as the ground
studies' isolated wires), the substrate plate (SUB), and metal P on the layer d = 1 or 2 below or above:
  plane        a solid plane over the whole window
  x1 / x4      stripes along the wire (x) at 1x / 4x the layer's minimum pitch, one centred under / over the wire
  y1 / y4      stripes across the wire (y), the same pitches
Window: the wire grown by 4 um + the vertical distance to P; graded panels (fine near the wire).  Same solver
settings as Third_Layer_Study (conformal coatings only within 2 um of the wire).
Reported per case: SUB, P, total (FastCap2 self); the substrate factor SUB / SUB(no metal).
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Ground")]
import argparse, hashlib, json, math, os, sys, time, types
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import Captable_Gen as G
import Stack

LAYERS, ORDER, MEDIA, SUB_Z = G.LAYERS, G.ORDER, G.MEDIA, G.SUB_Z
TARGETS = [l for l in ORDER if l != ORDER[-1]]           # li1 .. met4 (the top layer has no layer above)
KINDS = ("plane", "x1", "x4", "y1", "y4")
WHERES = (("below", 1), ("below", 2), ("above", 1), ("above", 2))
LENGTHS = (1.0, 3.0)
MESH, DIEL_MESH = 0.08, 0.3
FINE, COARSE, COAT_NEAR = 1.0, 0.4, 2.0
VERSION = 1
OUT = Stack.result_path("Ground_Skip_Study.jsonl", HERE)


def make_cases():
    C = {}
    for lay in TARGETS:
        i = ORDER.index(lay)
        for L in LENGTHS:
            C[f"GS/{lay}/L{L:g}/none"] = dict(layer=lay, L=L, where=None, d=0, kind=None)
            for where, d in WHERES:
                j = i - d if where == "below" else i + d
                if not 0 <= j < len(ORDER):
                    continue
                for k in KINDS:
                    C[f"GS/{lay}/L{L:g}/{where}{d}/{k}"] = dict(layer=lay, L=L, where=where, d=d, kind=k, player=ORDER[j])
    return C


CASES = make_cases()


def build(c, mesh):
    lay = LAYERS[c["layer"]]
    w, t, z0, L = lay["w"], lay["t"], lay["z"], c["L"]
    m = min(mesh, w / 2, t / 2)
    conds = {"A": [([-L / 2, -w / 2, z0], [L / 2, w / 2, z0 + t], m)]}
    reach = 4.0
    if c["kind"] is not None:
        P = LAYERS[c["player"]]
        reach += abs((P["z"] + P["t"] / 2) - (z0 + t / 2))
    X1, X2, Y1, Y2 = -L / 2 - reach, L / 2 + reach, -w / 2 - reach, w / 2 + reach
    hsub = z0 - SUB_Z[1]
    conds["SUB"] = G.graded_slab((X1, Y1), (X2, Y2), *SUB_Z, (-L / 2 - hsub, -w / 2 - hsub, L / 2 + hsub, w / 2 + hsub),
                                 max(2 * m, hsub / 3), max(8 * m, hsub))
    if c["kind"] is not None:
        P = LAYERS[c["player"]]
        pz1, pz2 = P["z"], P["z"] + P["t"]
        h = (z0 - pz2) if c["where"] == "below" else (pz1 - (z0 + t))
        env = []
        if c["kind"] == "plane":
            env += G.graded_slab((X1, Y1), (X2, Y2), pz1, pz2, (-L / 2 - FINE, -w / 2 - FINE, L / 2 + FINE, w / 2 + FINE),
                                 max(2 * m, h / 3), max(8 * m, h, COARSE))
        else:
            d, Pm = c["kind"][0], int(c["kind"][1:])
            pw = P["w"]; pitch = Pm * (P["w"] + P["s"])
            a1, a2 = (Y1, Y2) if d == "x" else (X1, X2)
            b1, b2 = (X1, X2) if d == "x" else (Y1, Y2)
            k = math.floor(a1 / pitch) - 1
            while k * pitch < a2:
                cen = k * pitch
                c1, c2 = max(cen - pw / 2, a1), min(cen + pw / 2, a2)
                if c2 - c1 > 1e-6:
                    near = abs(cen) < FINE + w
                    parts = [(b1, -FINE - L / 2, COARSE), (-FINE - L / 2, FINE + L / 2, max(m, pw / 4)), (FINE + L / 2, b2, COARSE)] \
                        if near else [(b1, b2, COARSE)]
                    for t1, t2, md in parts:
                        if t2 - t1 > 1e-6:
                            env.append(([t1, c1, pz1], [t2, c2, pz2], md) if d == "x" else ([c1, t1, pz1], [c2, t2, pz2], md))
                k += 1
        conds["P"] = env
    window = ([X1, Y1, SUB_Z[0]], [X2, Y2, MEDIA[-1][2]])
    return window, conds


def settings():
    st = types.SimpleNamespace(mesh=MESH, diel_mesh=DIEL_MESH, margin=1.0, depth=None, tol=1e-3, uniform=None)
    if getattr(MEDIA, "coats", None):
        st.coat_near = (-COAT_NEAR, -COAT_NEAR, COAT_NEAR, COAT_NEAR)
    return st


def key(c):
    blob = json.dumps([VERSION, c, MESH, DIEL_MESH, FINE, COARSE, COAT_NEAR, MEDIA, LAYERS, SUB_Z,
                       getattr(MEDIA, "coats", None)], sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def run_one(task):
    cid, c = task
    import Fc_Cap3d as F
    st = settings()
    win, conds = build(c, st.mesh)
    t0 = time.time()
    p, _, nrect = F.build_geometry(win, MEDIA, conds, st, cid)
    C = np.array(p.solve()) * 1e9
    n = [x.split("%")[0] for x in p.conductors()]
    i = n.index("A")
    row = {m: float(-C[i, j]) for j, m in enumerate(n) if j != i}
    return dict(case=cid, key=key(c), self=float(C[i, i]), row=row, rects=nrect, sec=time.time() - t0)


def summary(res):
    got = {cid: res[key(c)] for cid, c in CASES.items() if key(c) in res}
    print(f"solved {len(got)} of {len(CASES)} cases.  fF; SUB factor = SUB / SUB(no metal)")
    for lay in TARGETS:
        for L in LENGTHS:
            ref = got.get(f"GS/{lay}/L{L:g}/none")
            if not ref:
                continue
            s0 = ref["row"]["SUB"]
            print(f"\n  {lay} L{L:g}: no metal: SUB {s0:.4f}  total {ref['self']:.4f}")
            print(f"    {'case':<16}{'SUB':>8}{'factor':>8}{'to P':>8}{'total':>8}")
            for where, d in WHERES:
                for k in KINDS:
                    g = got.get(f"GS/{lay}/L{L:g}/{where}{d}/{k}")
                    if g:
                        print(f"    {where + str(d) + ' ' + k:<16}{g['row']['SUB']:8.4f}{g['row']['SUB'] / s0:8.3f}"
                              f"{g['row'].get('P', 0):8.4f}{g['self']:8.4f}")
    print(f"\nsolver time in the results file: {sum(r.get('sec', 0) for r in res.values()) / 3600:.1f} core-hours")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.list:
        print(f"{len(CASES)} cases (one solve each)"); sys.exit()
    res = G.load(a.out)
    if a.summary:
        summary(res); sys.exit()
    tasks = [(cid, c) for cid, c in CASES.items() if key(c) not in res]
    tasks = Stack.pending(tasks, lambda t: t[0])
    tasks.sort(key=lambda t: (t[1]["kind"] is not None, t[1]["kind"] == "plane"))     # the references first
    print(f"{len(CASES)} cases, {len(tasks)} solves to run, {a.jobs} at a time -> {a.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        for n, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            with open(a.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  [{n}/{len(tasks)}] {r['case']:<30} SUB={r['row']['SUB']:.5f} fF  {r['sec']:.0f} s   "
                  f"({time.time() - t0:.0f} s elapsed)", flush=True)
    summary(G.load(a.out))