#!/usr/bin/env python3
"""Crossings with metal on a third layer: below the lower wire or above the upper wire (research study, Dec 30).

Why: pex's crossing value has no term for metal on the layer under the lower wire or over the upper wire; the
crossing table is solved with nothing there.  On caravel a met2 stub crossing a long met3 wire over a dense met1 bus
came out pex 0.196 fF, fsv 0.136 (+44%); with the other nets' met1 taken away fsv gave 0.221.  met2-met3 crossings
are ~19% high there.  This study measures the factor C(with third-layer metal) / C(without) for solid planes and for
stripes of several pitches in both directions, so a model term can be chosen (not decided yet: no table is written).

    python3 Crossings/Third_Layer_Study.py --list
    python3 Crossings/Third_Layer_Study.py --jobs 8              # solve (resumable: Third_Layer_Study.jsonl)
    python3 Crossings/Third_Layer_Study.py --summary
    python3 Crossings/Third_Layer_Study.py --write Third_Layer_Sky130.cfg   # the table pex reads (INTERLAYER_THIRD_FILE)

Geometry: the table's crossing (Interlayer_Study.build as Interlayer_Gen makes it): A on the lower layer along x,
B on the upper layer along y, 8 um wires, minimum widths, the same solver settings.  Third-layer metal (grounded,
like other nets in pex) on the layer below A ("below") or above B ("above"), over the whole window:
  plane          a solid plane
  xP / yP        stripes of minimum width along x (parallel to A) / along y (parallel to B), at P x the layer's
                 minimum pitch (P = 1, 2, 4); one stripe centred under / over the crossing
  xP+ / yP+      the same, shifted by half a pitch (no stripe centred at the crossing); P = 1 and 2
Stripes have fine panels within 1.5 um of the crossing and 0.4 um panels elsewhere; conformal coatings only
on metal reaching within 2 um of the crossing (every case alike, the ground studies' SAMPEX_COAT_NEAR).
Environments of A and B: open (no same-layer neighbours) and C0 (three at minimum spacing on every side, the
table's C0 case).  li1 has nothing below it; the top layer nothing above it.
Reported: factor = C(case) / C(no third-layer metal, same environment).
Table (--write), per layer pair and side, for pex's INTERLAYER_THIRD (Interlayer.cpp):
  KC0 = 1 - factor(plane, C0 environment)               the share of C0 a plane removes
  KX  = 1 - (f_open C_open - f_C0 C0) / (C_open - C0)   the share of the open-sides part (C - C0) a plane removes
  E <density> <effect>  effect = (1 - f(stripes)) / (1 - f(plane)) in the open environment, mean over the stripe
                        directions and positions of that pitch; density = stripe width / pitch; E 1 1 for the plane
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings")]
import argparse, hashlib, json, math, os, sys, time, types
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Captable_Gen as G
import Interlayer_Study as IS
import Interlayer_Gen as IG
import Stack

LAYERS, MEDIA, SUB_Z, ORDER = G.LAYERS, G.MEDIA, G.SUB_Z, G.ORDER
PAIRS = IG.PAIRS
X_L = IG.X_L
ENVS = {"open": {"A+": "open", "A-": "open", "B+": "open", "B-": "open"}, "C0": {}}
KINDS = ["plane"] + [f"{d}{p}" for d in "xy" for p in (1, 2, 4)] + [f"{d}{p}+" for d in "xy" for p in (1, 2)]
VERSION = 1
FINE, COARSE = 1.5, 0.4     # um: stripes meshed finely within FINE of the crossing, COARSE panels elsewhere
COAT_NEAR = 2.0             # um: conformal coatings only on metal reaching within this of the crossing (as the
                            # ground studies: SAMPEX_COAT_NEAR, checked within 0.3-0.9%); the same for every case
OUT = Stack.result_path("Third_Layer_Study.jsonl", HERE)


def third_layer(lo, hi, where):
    i = ORDER.index(lo if where == "below" else hi) + (-1 if where == "below" else 1)
    return ORDER[i] if 0 <= i < len(ORDER) else None


def make_cases(pairs):
    C = {}
    for lo, hi in pairs:
        for env in ENVS:
            C[f"TL/{lo}-{hi}/{env}/none"] = dict(lo=lo, hi=hi, env=env, where=None, kind=None)
            for where in ("below", "above"):
                lay = third_layer(lo, hi, where)
                if lay is None:
                    continue
                for k in KINDS:
                    C[f"TL/{lo}-{hi}/{env}/{where}/{k}"] = dict(lo=lo, hi=hi, env=env, where=where, layer=lay, kind=k)
    return C


def build(c, mesh):
    case = IG.mk("cross", c["lo"], c["hi"], ENVS[c["env"]])
    win, conds = IS.build(case, X_L, mesh)
    if c["kind"] is None:
        return win, conds
    (X1, Y1, _), (X2, Y2, _) = win
    L3 = LAYERS[c["layer"]]
    z1, z2 = L3["z"], L3["z"] + L3["t"]
    m = min(mesh, min(case["wA"], case["wB"]) / 2)
    env = list(conds.get("ENV", []))
    if c["kind"] == "plane":
        ref = c["lo"] if c["where"] == "below" else c["hi"]
        h = (LAYERS[c["lo"]]["z"] - z2) if c["where"] == "below" else (z1 - (LAYERS[c["hi"]]["z"] + LAYERS[c["hi"]]["t"]))
        env += G.graded_slab((X1, Y1), (X2, Y2), z1, z2, (-1.5, -1.5, 1.5, 1.5), max(2 * m, h / 3), max(8 * m, h))
    else:
        d, rest = c["kind"][0], c["kind"][1:]
        shift = rest.endswith("+")
        P = int(rest.rstrip("+"))
        w = L3["w"]; pitch = P * (L3["w"] + L3["s"])
        a1, a2 = (Y1, Y2) if d == "x" else (X1, X2)          # stripes along x are placed in y, and the other way
        k = math.floor(a1 / pitch) - 1
        while k * pitch < a2:
            cen = k * pitch + (pitch / 2 if shift else 0.0)
            c1, c2 = max(cen - w / 2, a1), min(cen + w / 2, a2)
            if c2 - c1 > 1e-6:
                # fine panels only near the crossing: the stripe is cut into a middle part (|t| < FINE) and two coarse
                # ends (one conductor, so the shared faces drop out); a stripe far from the crossing is all coarse
                fine_here = abs(cen) < FINE
                b1, b2 = (X1, X2) if d == "x" else (Y1, Y2)
                parts = ([(b1, -FINE, COARSE), (-FINE, FINE, m), (FINE, b2, COARSE)] if fine_here
                         else [(b1, b2, COARSE)])
                for t1, t2, md in parts:
                    if d == "x":
                        env.append(([t1, c1, z1], [t2, c2, z2], md))
                    else:
                        env.append(([c1, t1, z1], [c2, t2, z2], md))
            k += 1
    conds["ENV"] = env
    return win, conds


def settings(a):
    st = types.SimpleNamespace(mesh=a.mesh, diel_mesh=a.diel_mesh, margin=1.0, depth=None, tol=1e-3, uniform=None)
    if getattr(MEDIA, "coats", None):
        st.coat_near = (-COAT_NEAR, -COAT_NEAR, COAT_NEAR, COAT_NEAR)
    return st


def key(c, a):
    blob = json.dumps([VERSION, c, X_L, FINE, COARSE, COAT_NEAR, a.mesh, a.diel_mesh, MEDIA, LAYERS, SUB_Z, IS.MARGIN, getattr(MEDIA, "coats", None)],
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
    print(f"solved {len(got)} of {len(cases)} cases.  factor = C / C(no third-layer metal, same environment)")
    for lo, hi in sorted({(c["lo"], c["hi"]) for c in cases.values()}, key=lambda p: ORDER.index(p[0])):
        for where in ("below", "above"):
            lay = third_layer(lo, hi, where)
            if lay is None:
                continue
            print(f"\n  {lo}-{hi}, {lay} {where}" + "".join(f"{k:>8}" for k in KINDS))
            for env in ENVS:
                ref = got.get(f"TL/{lo}-{hi}/{env}/none")
                cells = [f"{got[f'TL/{lo}-{hi}/{env}/{where}/{k}'] / ref:8.3f}" if (ref and f"TL/{lo}-{hi}/{env}/{where}/{k}" in got)
                         else f"{'-':>8}" for k in KINDS]
                print(f"    {env:<5} {('%.4f' % ref) if ref else '-':>7}" + "".join(cells))
    tot = sum(r.get("sec", 0) for r in res.values())
    print(f"\nsolver time in the results file: {tot / 3600:.1f} core-hours")


def write(cases, res, a, path):
    got = {cid: res[key(c, a)]["AB"] for cid, c in cases.items() if key(c, a) in res}
    L = [f"# SAMPEX third-layer factors for crossings (INTERLAYER_THIRD_FILE), {G.STACK.NAME} stack.",
         "# Written by Cap_Table_Generator/Crossings/Third_Layer_Study.py from FastCap2 solves (8 um minimum-width crossings).",
         "# Metal on the layer below the lower wire / above the upper wire: C = C0 (1 - KC0 e) + (C - C0) (1 - KX e),",
         "# e from the metal density around the crossing (E rows; 0 at density 0).",
         "RADIUS 2.0", ""]
    missing = []
    for lo, hi in sorted({(c["lo"], c["hi"]) for c in cases.values()}, key=lambda p: ORDER.index(p[0])):
        for where in ("below", "above"):
            lay = third_layer(lo, hi, where)
            if lay is None:
                continue
            t = f"TL/{lo}-{hi}"
            need = [f"{t}/{e}/none" for e in ENVS] + [f"{t}/{e}/{where}/{k}" for e in ENVS for k in KINDS]
            if any(n not in got for n in need):
                missing.append(f"{lo}-{hi} {where}"); continue
            Co, C0 = got[f"{t}/open/none"], got[f"{t}/C0/none"]
            fo, f0 = got[f"{t}/open/{where}/plane"] / Co, got[f"{t}/C0/{where}/plane"] / C0
            kc0 = 1 - f0
            kx = 1 - (fo * Co - f0 * C0) / (Co - C0)
            L3 = LAYERS[lay]
            L += [f"THIRD {lo} {hi} {where.upper()}    # metal on {lay}; open {Co:.5f} fF, C0 {C0:.5f} fF; plane: open x{fo:.3f}, C0 x{f0:.3f}",
                  f"  KC0 {kc0:.4f}", f"  KX {kx:.4f}"]
            for P in (4, 2, 1):
                ks = [k for k in KINDS if k != "plane" and int(k[1:].rstrip("+")) == P]
                fs = [got[f"{t}/open/{where}/{k}"] / Co for k in ks]
                eff = (1 - sum(fs) / len(fs)) / (1 - fo)
                L.append(f"  E {L3['w'] / (P * (L3['w'] + L3['s'])):.4f} {min(1.0, eff):.4f}    # stripes at {P}x minimum pitch")
            L += ["  E 1 1    # plane", "END", ""]
    if missing:
        print("incomplete (left out): " + ", ".join(missing))
    open(path, "w").write("\n".join(L) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=",".join(f"{lo}-{hi}" for lo, hi in PAIRS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--mesh", type=float, default=0.08)
    ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--write", default=None, help="write the INTERLAYER_THIRD table pex reads")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    pairs = [tuple(p.split("-")) for p in a.pairs.split(",") if p]
    bad = [p for p in pairs if p not in PAIRS]
    if bad:
        ap.error(f"unknown layer pair(s) {bad}; the stack has {PAIRS}")
    cases = make_cases(pairs)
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
    tasks.sort(key=lambda t: (t[1]["kind"] == "plane", t[1]["env"] == "C0"), reverse=True)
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
