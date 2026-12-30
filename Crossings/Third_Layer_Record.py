#!/usr/bin/env python3
"""Where the charge goes when third-layer metal is added to a crossing (research study, Dec 30).

Third_Layer_Study.py recorded only C_AB.  pex's first INTERLAYER_THIRD test cut C_AB as the study says, but the
nets' totals fell on caravel (median -3.8% -> -11.4%): the field taken from the crossing goes somewhere (mostly to the
third-layer metal), and pex dropped it.  This study solves a subset of the same cases with the third-layer metal as
its own conductor P and records the full rows of A and B: coupling to B, to P, to the same-layer neighbours (ENV), to
the substrate (SUB), and the diagonal (the conductor's total, including its capacitance to infinity).

    python3 Crossings/Third_Layer_Record.py --list
    python3 Crossings/Third_Layer_Record.py --jobs 6          # solve (resumable: Third_Layer_Record.jsonl)
    python3 Crossings/Third_Layer_Record.py --summary

Geometry: exactly Third_Layer_Study's (its build, settings and mesh rules), cases none / plane / x1 / y1 / y4 for
each layer pair and side, environments open and C0.
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings")]
import argparse, hashlib, json, os, sys, time
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Third_Layer_Study as TL
import Stack

KINDS = ("plane", "x1", "y1", "y4")
VERSION = 1
OUT = Stack.result_path("Third_Layer_Record.jsonl", HERE)


def make_cases(pairs):
    C = {}
    for lo, hi in pairs:
        for env in TL.ENVS:
            C[f"TR/{lo}-{hi}/{env}/none"] = dict(lo=lo, hi=hi, env=env, where=None, kind=None)
            for where in ("below", "above"):
                lay = TL.third_layer(lo, hi, where)
                if lay is None:
                    continue
                for k in KINDS:
                    C[f"TR/{lo}-{hi}/{env}/{where}/{k}"] = dict(lo=lo, hi=hi, env=env, where=where, layer=lay, kind=k)
    return C


def build(c, mesh):
    """Third_Layer_Study's geometry, with the third-layer metal moved out of ENV into its own conductor P"""
    win, conds = TL.build(c, mesh)
    if c["kind"] is None:
        return win, conds
    base_win, base = TL.build(dict(c, kind=None), mesh)
    n_base = len(base.get("ENV", []))
    env = conds["ENV"]
    conds["P"] = env[n_base:]
    if n_base:
        conds["ENV"] = env[:n_base]
    else:
        del conds["ENV"]
    return win, conds


def key(c, a):
    blob = json.dumps([VERSION, c, TL.X_L, TL.FINE, TL.COARSE, TL.COAT_NEAR, a.mesh, a.diel_mesh, TL.MEDIA, TL.LAYERS,
                       TL.SUB_Z, TL.IS.MARGIN, getattr(TL.MEDIA, "coats", None)], sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def run_one(task):
    cid, c, a = task
    import Fc_Cap3d as F
    st = TL.settings(a)
    win, conds = build(c, st.mesh)
    t0 = time.time()
    p, _, nrect = F.build_geometry(win, TL.MEDIA, conds, st, cid)
    C = np.array(p.solve()) * 1e9
    n = [x.split("%")[0] for x in p.conductors()]
    rows = {}
    for w in ("A", "B"):
        i = n.index(w)
        rows[w] = {"self": float(C[i, i]), **{m: float(-C[i, j]) for j, m in enumerate(n) if j != i}}
    return dict(case=cid, key=key(c, a), AB=rows["A"]["B"], rows=rows, rects=nrect, sec=time.time() - t0)


def summary(cases, res, a):
    got = {cid: res[key(c, a)] for cid, c in cases.items() if key(c, a) in res}
    print(f"solved {len(got)} of {len(cases)} cases.  fF; change = case - none (same environment)")
    for lo, hi in sorted({(c["lo"], c["hi"]) for c in cases.values()}, key=lambda p: TL.ORDER.index(p[0])):
        for env in TL.ENVS:
            ref = got.get(f"TR/{lo}-{hi}/{env}/none")
            if not ref:
                continue
            for w in ("A", "B"):
                r0 = ref["rows"][w]
                print(f"\n  {lo}-{hi} {env}, wire {w} ({lo if w == 'A' else hi}):  none: self {r0['self']:.4f}  AB {ref['AB']:.4f}"
                      f"  SUB {r0.get('SUB', 0):.4f}  ENV {r0.get('ENV', 0):.4f}")
                print(f"    {'case':<14}{'d self':>9}{'d AB':>9}{'to P':>9}{'d SUB':>9}{'d ENV':>9}   (to P) / (-d AB)")
                for where in ("below", "above"):
                    for k in KINDS:
                        g = got.get(f"TR/{lo}-{hi}/{env}/{where}/{k}")
                        if not g:
                            continue
                        r = g["rows"][w]
                        dab = g["AB"] - ref["AB"]
                        print(f"    {where + ' ' + k:<14}{r['self'] - r0['self']:9.4f}{dab:9.4f}{r.get('P', 0):9.4f}"
                              f"{r.get('SUB', 0) - r0.get('SUB', 0):9.4f}{r.get('ENV', 0) - r0.get('ENV', 0):9.4f}"
                              f"   {(r.get('P', 0) / -dab) if dab < 0 else float('nan'):8.2f}")
    tot = sum(r.get("sec", 0) for r in res.values())
    print(f"\nsolver time in the results file: {tot / 3600:.1f} core-hours")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=",".join(f"{lo}-{hi}" for lo, hi in TL.PAIRS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--mesh", type=float, default=0.08)
    ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    pairs = [tuple(p.split("-")) for p in a.pairs.split(",") if p]
    bad = [p for p in pairs if p not in TL.PAIRS]
    if bad:
        ap.error(f"unknown layer pair(s) {bad}; the stack has {TL.PAIRS}")
    cases = make_cases(pairs)
    if a.list:
        print(f"{len(cases)} cases (one solve each)"); sys.exit()
    res = TL.G.load(a.out)
    if a.summary:
        summary(cases, res, a); sys.exit()
    tasks = [(cid, c, a) for cid, c in cases.items() if key(c, a) not in res]
    tasks = Stack.pending(tasks, lambda t: t[0])
    tasks.sort(key=lambda t: (t[1]["kind"] is not None, t[1]["env"] == "C0"))   # the reference cases first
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
    summary(cases, TL.G.load(a.out), a)