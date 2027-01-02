#!/usr/bin/env python3
"""Crossings with long wires: how much the coupling grows past the table's 8 um wires (research study, Dec 30).

Why: the crossing table (Interlayer_Gen) and the arm table (Arm_Study) are solved on 8 um wires (arms ~4 um), and
pex takes that as the full value of a crossing.  On the Sky130 ITF stack the coupling keeps rising with longer wires
(FastCap2, lone met1-met2 minimum widths: 8 um 0.184 fF, 16 um 0.216 fF; fsv 0.42 um wide: 8 um 0.288, 20 um 0.326,
40 um 0.345).  With one neighbour on each side at minimum spacing it still rose 50% from 8 to 40 um (fsv); with
three neighbours on each side it did not.  On caravel this leaves met1-met2 crossings ~9% low.  This study measures
the growth by wire length, by which wire is long, and by how far the nearest neighbours are.  --write makes the
INTERLAYER_LONGARM table from it (V2).

    python3 Crossings/Long_Arm_Study.py --list
    python3 Crossings/Long_Arm_Study.py --jobs 8                 # solve (resumable: Long_Arm_Study.jsonl)
    python3 Crossings/Long_Arm_Study.py --pairs met1-met2 --jobs 8
    python3 Crossings/Long_Arm_Study.py --summary
    python3 Crossings/Long_Arm_Study.py --write Long_Arm_Sky130.cfg     # the table pex reads (INTERLAYER_LONGARM_FILE)

Geometry: the table's crossing (Interlayer_Study.build as Interlayer_Gen makes it): A on the lower layer along x,
B on the upper layer along y, crossing at the origin, minimum widths, the same solver settings.  Both wires are
built L long; for "A" cases B and B's neighbours are then cut back to the table's 8 um, for "B" cases A and A's
neighbours.  Same-layer neighbours run the full length of their wire.  Wires and neighbours have fine panels within 1.5 um
of the crossing and 0.3 um panels along their length further out; conformal coatings only on metal reaching within
2 um of the crossing (every case alike, the 8 um reference too).
Environments (both wires alike):
  open   no neighbours
  g1     one neighbour each side at minimum spacing (depth 1)
  g3     one neighbour each side at 3x minimum spacing (depth 1)
  g7     one neighbour each side at 7x minimum spacing (depth 1)
  C0     three neighbours each side at minimum spacing (the table's C0 case)
Lengths: 8 (the table point), 16, 24, 32 um (--lengths to change).
Reported: factor = C(case) / C(8 um, same environment).
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings")]
import argparse, hashlib, json, os, sys, time, types
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Captable_Gen as G
import Interlayer_Study as IS
import Interlayer_Gen as IG
import Stack

LAYERS, MEDIA, SUB_Z = G.LAYERS, G.MEDIA, G.SUB_Z
PAIRS = IG.PAIRS
X_L = IG.X_L
ENVS = {"open": {"A+": "open", "A-": "open", "B+": "open", "B-": "open"},
        "g1": {k: ("s", 1) for k in ("A+", "A-", "B+", "B-")},
        "g3": {k: ("3s", 1) for k in ("A+", "A-", "B+", "B-")},
        "g7": {k: ("7s", 1) for k in ("A+", "A-", "B+", "B-")},
        "C0": {}}
WHICH = ("both", "A", "B")
VERSION = 1
FINE, COARSE = 1.5, 0.3     # um: wires and neighbours meshed finely within FINE of the crossing, COARSE panels
                            # along their length further out (every case, the 8 um reference too)
COAT_NEAR = 2.0             # um: conformal coatings only on metal reaching within this of the crossing (as the
                            # ground studies: SAMPEX_COAT_NEAR, checked within 0.3-0.9%)
OUT = Stack.result_path("Long_Arm_Study.jsonl", HERE)


def make_cases(pairs, lengths):
    C = {}
    for lo, hi in pairs:
        for env in ENVS:
            C[f"LA/{lo}-{hi}/{env}/L{X_L:g}"] = dict(lo=lo, hi=hi, env=env, L=X_L, which="both")
            for L in lengths:
                if L == X_L:
                    continue
                for w in WHICH:
                    C[f"LA/{lo}-{hi}/{env}/L{L:g}/{w}"] = dict(lo=lo, hi=hi, env=env, L=L, which=w)
    return C


def grade(b):
    """a wire / neighbour box -> fine middle (within FINE of the crossing along its length) and coarse ends"""
    lo3, hi3, md = b
    ax = 0 if (hi3[0] - lo3[0]) >= (hi3[1] - lo3[1]) else 1        # its long direction
    out = []
    for t1, t2, m in ((lo3[ax], -FINE, COARSE), (-FINE, FINE, md), (FINE, hi3[ax], COARSE)):
        t1, t2 = max(t1, lo3[ax]), min(t2, hi3[ax])
        if t2 - t1 > 1e-6:
            a, b2 = list(lo3), list(hi3)
            a[ax], b2[ax] = t1, t2
            out.append((a, b2, max(m, md)))
    return out


def build(c, mesh):
    win, conds = build_plain(c, mesh)
    for name in ("A", "B", "ENV"):
        if name in conds:
            conds[name] = [g for b in conds[name] for g in grade(b)]
    return win, conds


def build_plain(c, mesh):
    case = IG.mk("cross", c["lo"], c["hi"], ENVS[c["env"]], Ls=(c["L"],))
    win, conds = IS.build(case, c["L"], mesh)
    if c["which"] == "both" or c["L"] == X_L:
        return win, conds
    h = X_L / 2
    zA, zB = LAYERS[c["lo"]]["z"], LAYERS[c["hi"]]["z"]
    if c["which"] == "A":                # B (along y) and B's neighbours back to +-4 um
        cut_z, axis = zB, 1
    else:                                # A (along x) and A's neighbours back to +-4 um
        cut_z, axis = zA, 0

    def cut(b):
        lo3, hi3, md = b
        if abs(lo3[2] - cut_z) > 1e-9:
            return b
        lo3, hi3 = list(lo3), list(hi3)
        lo3[axis], hi3[axis] = max(lo3[axis], -h), min(hi3[axis], h)
        return (lo3, hi3, md)
    for name in ("A", "B", "ENV"):
        if name in conds:
            conds[name] = [cut(b) for b in conds[name]]
    return win, conds


def settings(a):
    st = types.SimpleNamespace(mesh=a.mesh, diel_mesh=a.diel_mesh, margin=1.0, depth=None, tol=1e-3, uniform=None)
    if getattr(MEDIA, "coats", None):
        st.coat_near = (-COAT_NEAR, -COAT_NEAR, COAT_NEAR, COAT_NEAR)
    return st


def key(c, a):
    blob = json.dumps([VERSION, c, FINE, COARSE, COAT_NEAR, a.mesh, a.diel_mesh, MEDIA, LAYERS, SUB_Z, IS.MARGIN, getattr(MEDIA, "coats", None)],
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def run_one(task):
    cid, c, a = task
    import Fc_Cap3d as F
    st = settings(a)
    win, conds = build(c, st.mesh)
    t0 = time.time()
    p, _, nrect = F.build_geometry(win, MEDIA, conds, st, cid)
    C = np.array(p.solve()) * 1e9
    n = [x.split("%")[0] for x in p.conductors()]
    return dict(case=cid, key=key(c, a), AB=float(-C[n.index("A"), n.index("B")]), rects=nrect, sec=time.time() - t0)


def summary(cases, res, a):
    got = {cid: res[key(c, a)]["AB"] for cid, c in cases.items() if key(c, a) in res}
    print(f"solved {len(got)} of {len(cases)} cases.  factor = C / C(8 um, same environment); C at 8 um in fF")
    for lo, hi in sorted({(c["lo"], c["hi"]) for c in cases.values()}, key=lambda p: IG.ORDER.index(p[0])):
        lengths = sorted({c["L"] for c in cases.values() if c["lo"] == lo and c["L"] != X_L})
        print(f"\n  {lo}-{hi}" + "".join(f"{f'L{L:g} {w}':>12}" for L in lengths for w in WHICH))
        for env in ENVS:
            ref = got.get(f"LA/{lo}-{hi}/{env}/L{X_L:g}")
            cells = []
            for L in lengths:
                for w in WHICH:
                    v = got.get(f"LA/{lo}-{hi}/{env}/L{L:g}/{w}")
                    cells.append(f"{v / ref:12.3f}" if (v is not None and ref) else f"{'-':>12}")
            print(f"    {env:<5} {('%.4f' % ref) if ref else '-':>7}" + "".join(cells))
    tot = sum(r.get("sec", 0) for r in res.values())
    print(f"\nsolver time in the results file: {tot / 3600:.1f} core-hours")


ENV_GAP = {"open": 0, "g1": 1, "g3": 3, "g7": 7, "C0": 1}      # nearest-neighbour gap in minimum spacings (0 = none)
ENV_DEPTH = {"open": 0, "g1": 1, "g3": 1, "g7": 1, "C0": 3}     # how many neighbours in a row on each side


def write(cases, res, a, path):
    """LONGARM tables: per layer pair and environment, factor rows by wire length (A long, B long, both long)"""
    got = {cid: res[key(c, a)]["AB"] for cid, c in cases.items() if key(c, a) in res}
    L = [f"# SAMPEX long-wire factors for crossings (INTERLAYER_LONGARM_FILE), {G.STACK.NAME} stack.",
         "# Written by Cap_Table_Generator/Crossings/Long_Arm_Study.py from FastCap2 solves (minimum widths).",
         "# factor = C(wires L um long) / C(8 um, the crossing table's wires), same environment on both wires.",
         "# ROW <environment> <L um> <A long> <B long> <both long>; environment: GAP <nearest neighbour gap in minimum",
         "# spacings, 0 = none> DEPTH <neighbours in a row>.", f"REFLENGTH {X_L:g}", ""]
    missing = []
    for lo, hi in sorted({(c["lo"], c["hi"]) for c in cases.values()}, key=lambda p: IG.ORDER.index(p[0])):
        lengths = sorted({c["L"] for c in cases.values() if c["lo"] == lo and c["L"] != X_L})
        L.append(f"LONGARM {lo} {hi}")
        for env in ENVS:
            ref = got.get(f"LA/{lo}-{hi}/{env}/L{X_L:g}")
            for Ln in lengths:
                v = [got.get(f"LA/{lo}-{hi}/{env}/L{Ln:g}/{w}") for w in WHICH]
                if ref is None or None in v:
                    missing.append(f"{lo}-{hi} {env} L{Ln:g}"); continue
                fb, fa, fbb = (x / ref for x in v)        # WHICH = both, A, B
                L.append(f"  ROW GAP {ENV_GAP[env]} DEPTH {ENV_DEPTH[env]}  {Ln:<4g} {fa:.4f} {fbb:.4f} {fb:.4f}    # {env}")
        L += ["END", ""]
    if missing:
        print("incomplete (left out): " + ", ".join(missing))
    open(path, "w").write("\n".join(L) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=",".join(f"{lo}-{hi}" for lo, hi in PAIRS))
    ap.add_argument("--lengths", default="8,16,24,32", help="wire lengths in um (8 = the table point)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--mesh", type=float, default=0.08)
    ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--write", default=None, help="write the INTERLAYER_LONGARM table pex reads")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    pairs = [tuple(p.split("-")) for p in a.pairs.split(",") if p]
    bad = [p for p in pairs if p not in PAIRS]
    if bad:
        ap.error(f"unknown layer pair(s) {bad}; the stack has {PAIRS}")
    lengths = [float(x) for x in a.lengths.split(",") if x]
    cases = make_cases(pairs, lengths)
    if a.list:
        for lo, hi in pairs:
            print(f"{lo}-{hi}: {sum(1 for c in cases.values() if c['lo'] == lo)} cases")
        print(f"{len(cases)} cases (one solve each)")
        sys.exit()
    res = G.load(a.out)
    if a.summary:
        summary(cases, res, a); sys.exit()
    if a.write:
        write(cases, res, a, a.write); sys.exit()
    tasks = [(cid, c, a) for cid, c in cases.items() if key(c, a) not in res]
    tasks = Stack.pending(tasks, lambda t: t[0])
    tasks.sort(key=lambda t: (t[1]["L"], t[1]["env"] == "C0"), reverse=True)     # longest (slowest) first
    print(f"{len(cases)} cases, {len(tasks)} solves to run, {a.jobs} at a time -> {a.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        for n, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            with open(a.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  [{n}/{len(tasks)}] {r['case']:<34} C_AB={r['AB']:.5f} fF  {r['sec']:.0f} s   "
                  f"({time.time() - t0:.0f} s elapsed)", flush=True)
    summary(cases, G.load(a.out), a)
