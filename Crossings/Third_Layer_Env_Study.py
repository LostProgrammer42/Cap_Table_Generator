#!/usr/bin/env python3
"""Third-layer metal under / over a crossing, against the crossing's own surroundings (Dec 31).

Why: Third_Layer_Study solved the effect of a plane for two surroundings only (no neighbours; minimum-spaced neighbours
on every side) and 8 um wires, and pex blends the two by size (C - C0).  On caravel that cut is too strong: crossings need
about x0.87, it gives x0.76.  Checked with fsv on synthetic crossings before this study was written (met1-met2 over a li1
plane, real factor / pex's): no neighbours 0.64 / 0.63, neighbours at 2x 0.98 / 0.80, at 4x 0.96 / 0.70 (min spacings);
wire arms of 0.3 um 0.80 / 0.63.  Metal density (random 10 / 25%) was mostly right already, so it is not in this study.

Geometry: the crossing table's (A on the lower layer along x, B on the upper along y, 8 um, minimum widths), with a solid
grounded plane on the layer below A ("below") or above B ("above"), and without it.  factor = C(plane) / C(none).
Settings (all solved with none / below / above):
  all g          neighbours g minimum spacings away on all four sides (g = 1, 2, 4, 8; depth 3), and open
  A g / B g      neighbours on both sides of only wire A / only wire B (g = 2, 4, 8)
  A+ 4, B+ 4, A+B+ 4   neighbours on one side of A, of B, of each
  arms ...       no neighbours, wires cut to arms (um from the crossing's edge; "ref" = the full 8 um wire)
  all 4 arms ... neighbours at 4x and short arms together (do the two effects combine?)

    python3 Crossings/Third_Layer_Env_Study.py --list
    python3 Crossings/Third_Layer_Env_Study.py --jobs 8        # resumable: Results/<stack>/Third_Layer_Env_Study.jsonl
    python3 Crossings/Third_Layer_Env_Study.py --summary
    python3 Crossings/Third_Layer_Env_Study.py --write ../SAM_PEX/Tables/Sky130/Third_Layer_Sky130.cfg   # INTERLAYER_THIRD table

The table's model (taken = what the third layer takes off a crossing):
  taken = KX (C_open - C0) * a(A's sides) * b(B's sides) * r(A's arms) * r(B's arms) * E(metal density)
a, b and r are read from the settings that change one wire only; the settings that change both wires (or one side) are not
used and serve as the check (--check).  E comes from Third_Layer_Study.jsonl (stripes at 1x / 2x / 4x pitch).
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, os, sys, time
import concurrent.futures as cf
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Captable_Gen as G
import Interlayer_Study as IS
import Interlayer_Gen as IG
import Third_Layer_Study as TL
import Stack

LAYERS, MEDIA, SUB_Z, ORDER, PAIRS, X_L = G.LAYERS, G.MEDIA, G.SUB_Z, G.ORDER, IG.PAIRS, IG.X_L
VERSION = 1
OUT = Stack.result_path("Third_Layer_Env_Study.jsonl", HERE)
SIDES = ("A+", "A-", "B+", "B-")
R = ("ref", "ref")


def sides(**g):
    """{side: g in minimum spacings}; sides not named are open"""
    return {s: g.get(s.replace("+", "p").replace("-", "m")) for s in SIDES}


SETTINGS = {"open": (sides(), R, R)}
for _g in (1, 2, 4, 8):
    SETTINGS[f"all {_g}"] = (sides(Ap=_g, Am=_g, Bp=_g, Bm=_g), R, R)
for _g in (2, 4, 8):
    SETTINGS[f"A {_g}"] = (sides(Ap=_g, Am=_g), R, R)
    SETTINGS[f"B {_g}"] = (sides(Bp=_g, Bm=_g), R, R)
SETTINGS["A+ 4"] = (sides(Ap=4), R, R)
SETTINGS["B+ 4"] = (sides(Bp=4), R, R)
SETTINGS["A+B+ 4"] = (sides(Ap=4, Bp=4), R, R)
for _n, _A, _B in (("A 0.3/ref", (0.3, "ref"), R), ("B 0.3/ref", R, (0.3, "ref")), ("A 0.3/0.3", (0.3, 0.3), R), ("B 0.3/0.3", R, (0.3, 0.3)),
                   ("A 1/1", (1.0, 1.0), R), ("B 1/1", R, (1.0, 1.0)), ("both 1/1", (1.0, 1.0), (1.0, 1.0)), ("both 0.3/0.3", (0.3, 0.3), (0.3, 0.3))):
    SETTINGS[f"arms {_n}"] = (sides(), _A, _B)
SETTINGS["all 4 arms B 0.3/ref"] = (sides(Ap=4, Am=4, Bp=4, Bm=4), R, (0.3, "ref"))
SETTINGS["all 4 arms both 1/1"] = (sides(Ap=4, Am=4, Bp=4, Bm=4), (1.0, 1.0), (1.0, 1.0))


def make_cases(pairs):
    C = {}
    for lo, hi in pairs:
        for s in SETTINGS:
            for where in ("none", "below", "above"):
                if where != "none" and TL.third_layer(lo, hi, where) is None:
                    continue
                C[f"TE/{lo}-{hi}/{s}/{where}"] = dict(lo=lo, hi=hi, setting=s, where=where)
    return C


def build(c, mesh):
    lo, hi = c["lo"], c["hi"]
    env, armA, armB = SETTINGS[c["setting"]]
    case = IG.mk("cross", lo, hi, {})

    def nbs(k):                     # neighbours of one side: [(gap, width)] outwards, the first g spacings away, the rest packed
        L = LAYERS[lo if k[0] == "A" else hi]
        return [] if env[k] is None else [(env[k] * L["s"], L["w"])] + [(L["s"], L["w"])] * (IG.DEPTH_REF - 1)
    case["nbs"] = {"A": IS.nb_set(case["wA"] / 2, nbs("A+"), nbs("A-")), "B": IS.nb_set(case["wB"] / 2, nbs("B+"), nbs("B-"))}
    win, conds = IS.build(case, X_L, mesh)
    wA, wB = case["wA"], case["wB"]

    def span(arms, other):
        return (-X_L / 2 if arms[0] == "ref" else -(other / 2 + arms[0])), (X_L / 2 if arms[1] == "ref" else other / 2 + arms[1])
    (p, q, md), = conds["A"]; x1, x2 = span(armA, wB); conds["A"] = [([x1, p[1], p[2]], [x2, q[1], q[2]], md)]
    (p, q, md), = conds["B"]; y1, y2 = span(armB, wA); conds["B"] = [([p[0], y1, p[2]], [q[0], y2, q[2]], md)]
    if c["where"] != "none":        # the plane, exactly as Third_Layer_Study's
        (X1, Y1, _), (X2, Y2, _) = win
        L3 = LAYERS[TL.third_layer(lo, hi, c["where"])]; z1, z2 = L3["z"], L3["z"] + L3["t"]
        m = min(mesh, min(wA, wB) / 2)
        h = (LAYERS[lo]["z"] - z2) if c["where"] == "below" else (z1 - (LAYERS[hi]["z"] + LAYERS[hi]["t"]))
        conds["ENV"] = list(conds.get("ENV", [])) + G.graded_slab((X1, Y1), (X2, Y2), z1, z2, (-1.5, -1.5, 1.5, 1.5), max(2 * m, h / 3), max(8 * m, h))
    return win, conds


def key(c, a):
    blob = json.dumps([VERSION, c, SETTINGS[c["setting"]], X_L, IG.DEPTH_REF, TL.COAT_NEAR, a.mesh, a.diel_mesh, MEDIA, LAYERS, SUB_Z, IS.MARGIN, getattr(MEDIA, "coats", None)],
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def run_one(task):
    import resource
    import Fc_Cap3d as F
    cid, c, a = task
    st = TL.settings(a)
    win, conds = build(c, st.mesh)
    t0 = time.time()
    p, _, nrect = F.build_geometry(win, MEDIA, conds, st, cid.replace(" ", "_"))
    C = np.array(p.solve()) * 1e9
    n = [x.split("%")[0] for x in p.conductors()]
    i, j = n.index("A"), n.index("B")
    return dict(case=cid, key=key(c, a), AB=float(-C[i, j]), selfA=float(C[i, i]), selfB=float(C[j, j]), rects=nrect, sec=time.time() - t0,
                peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))      # of this worker so far


def summary(cases, res, a):
    got = {cid: res[key(c, a)]["AB"] for cid, c in cases.items() if key(c, a) in res}
    print(f"solved {len(got)} of {len(cases)} cases.  factor = C(plane) / C(no plane), same setting")
    for lo, hi in sorted({(c["lo"], c["hi"]) for c in cases.values()}, key=lambda p: ORDER.index(p[0])):
        print(f"\n{lo}-{hi}{'':<18}{'C fF':>9}{'below':>8}{'above':>8}")
        for s in SETTINGS:
            g = lambda w: got.get(f"TE/{lo}-{hi}/{s}/{w}")
            b = g("none")
            f = lambda w: f"{g(w) / b:8.3f}" if b and g(w) is not None else f"{'-':>8}"
            print(f"  {s:<24}{('%9.5f' % b) if b else '        -'}{f('below')}{f('above')}")
    if res:
        print(f"\nsolver time {sum(r['sec'] for r in res.values()) / 3600:.1f} core-hours, largest worker {max(r.get('peak_gb', 0) for r in res.values()):.1f} GB")


def model(got, t, where):
    """The table's numbers of one layer pair and side, from the solved C_AB: dict with KX, side rows, arm rows (A, B)."""
    d = lambda s: got[f"{t}/{s}/none"] - got[f"{t}/{s}/{where}"]
    D = d("open")
    near = (max(d("all 1"), 0.0) / d("all 2")) ** 0.5       # at 1x only "all" was solved: the 2x -> 1x drop split evenly over the two wires
    out = dict(KX=D / (got[f"{t}/open/none"] - got[f"{t}/all 1/none"]), side={}, arm={})
    for w in "AB":
        rows = {g: d(f"{w} {g}") / D for g in (2, 4, 8)}
        rows[1] = rows[2] * near
        out["side"][w] = dict(sorted(rows.items()))
        out["arm"][w] = {0.3: d(f"arms {w} 0.3/0.3") / D, 1.0: d(f"arms {w} 1/1") / D}
    return out


def check(got, pairs):
    """factor from the model against the solved one, on the settings the model does not use"""
    import statistics as st
    err = []
    for lo, hi in pairs:
        for where in ("below", "above"):
            t = f"TE/{lo}-{hi}"
            if f"{t}/open/{where}" not in got:
                continue
            m = model(got, t, where); Co, C0 = got[f"{t}/open/none"], got[f"{t}/all 1/none"]
            a, b, ra, rb = m["side"]["A"], m["side"]["B"], m["arm"]["A"], m["arm"]["B"]
            share = {f"all {g}": a[g] * b[g] for g in (2, 4, 8)}
            share.update({"A+ 4": (1 + a[4]) / 2, "B+ 4": (1 + b[4]) / 2, "A+B+ 4": (1 + a[4]) * (1 + b[4]) / 4,
                          "arms A 0.3/ref": (1 + ra[0.3]) / 2, "arms B 0.3/ref": (1 + rb[0.3]) / 2,
                          "arms both 1/1": ra[1.0] * rb[1.0], "arms both 0.3/0.3": ra[0.3] * rb[0.3],
                          "all 4 arms B 0.3/ref": a[4] * b[4] * (1 + rb[0.3]) / 2, "all 4 arms both 1/1": a[4] * b[4] * ra[1.0] * rb[1.0]})
            for s, x in share.items():
                n = got[f"{t}/{s}/none"]
                err.append((100 * ((n - m["KX"] * (Co - C0) * x) / got[f"{t}/{s}/{where}"] - 1), f"{lo}-{hi} {where} {s}"))
    e = [abs(x) for x, _ in err]
    print(f"C with the third layer, model against solve, {len(e)} settings the table does not use: mean error {st.mean(e):.1f}%, worst:")
    for x, n in sorted(err, key=lambda q: -abs(q[0]))[:5]:
        print(f"  {n:<44}{x:+.1f}%")


def write(got, pairs, path, density_file):
    dens = {}
    for l in open(density_file):
        r = json.loads(l); dens[r["case"]] = r["AB"]
    L = [f"# SAMPEX third-layer table for crossings (INTERLAYER_THIRD_FILE), {G.STACK.NAME} stack.",
         "# Written by Cap_Table_Generator/Crossings/Third_Layer_Env_Study.py from FastCap2 solves (8 um minimum-width crossings).",
         "# Metal on the layer below the lower wire (A) / above the upper wire (B) takes off a crossing:",
         "#   KX (C_open - C0) * mean SIDEA of A's two sides * mean SIDEB of B's * mean ARMA of A's two arms * mean ARMB of B's * E(density)",
         "# SIDE rows: neighbours <n> minimum spacings away; ARM rows: arm length in um; E rows: metal density within RADIUS.",
         "RADIUS 2.0", ""]
    for lo, hi in pairs:
        for where in ("below", "above"):
            t = f"TE/{lo}-{hi}"
            if TL.third_layer(lo, hi, where) is None:
                continue
            lay = TL.third_layer(lo, hi, where); m = model(got, t, where); L3 = LAYERS[lay]
            L += [f"THIRD {lo} {hi} {where.upper()}    # metal on {lay}", f"  KX {m['KX']:.4f}"]
            for w in "AB":
                L += [f"  SIDE{w} {g} {v:.4f}" for g, v in m["side"][w].items()]
            for w in "AB":
                L += [f"  ARM{w} {x:g} {v:.4f}" for x, v in m["arm"][w].items()]
            o = f"TL/{lo}-{hi}/open"; ref = dens[f"{o}/none"]; full = 1 - dens[f"{o}/{where}/plane"] / ref
            for P in (4, 2, 1):
                ks = [k for k in TL.KINDS if k != "plane" and int(k[1:].rstrip("+")) == P]
                eff = (1 - sum(dens[f"{o}/{where}/{k}"] / ref for k in ks) / len(ks)) / full
                L.append(f"  E {L3['w'] / (P * (L3['w'] + L3['s'])):.4f} {min(1.0, eff):.4f}    # stripes at {P}x minimum pitch")
            L += ["  E 1 1    # plane", "END", ""]
    open(path, "w").write("\n".join(L).rstrip("\n") + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=",".join(f"{lo}-{hi}" for lo, hi in PAIRS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--mesh", type=float, default=0.08); ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--only", default=None, help="only cases whose name contains this")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many solves (tests)")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true"); ap.add_argument("--check", action="store_true", help="the table model against the settings it does not use")
    ap.add_argument("--write", default=None, metavar="FILE", help="write the INTERLAYER_THIRD table pex reads")
    ap.add_argument("--density", default=Stack.result_path("Third_Layer_Study.jsonl", HERE), help="Third_Layer_Study results (the E rows)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    pairs = [tuple(p.split("-")) for p in a.pairs.split(",") if p]
    if any(p not in PAIRS for p in pairs):
        ap.error(f"unknown layer pair; the stack has {PAIRS}")
    cases = make_cases(pairs)
    if a.list:
        print("\n".join(cases)); print(f"{len(cases)} cases (one solve each)"); sys.exit()
    res = G.load(a.out)
    if a.summary:
        summary(cases, res, a); sys.exit()
    if a.write or a.check:
        got = {cid: res[key(c, a)]["AB"] for cid, c in cases.items() if key(c, a) in res}
        if len(got) < len(cases):
            sys.exit(f"{len(cases) - len(got)} of {len(cases)} cases are not solved yet")
        check(got, pairs)
        if a.write:
            write(got, pairs, a.write, a.density)
        sys.exit()
    tasks = [(cid, c, a) for cid, c in cases.items() if key(c, a) not in res and (a.only is None or a.only in cid)]
    tasks = Stack.pending(tasks, lambda t: t[0])
    # biggest first (most neighbours, with a plane), so memory trouble shows at the start and no slow case is left for the end
    tasks.sort(key=lambda t: (sum(g is not None for g in SETTINGS[t[1]["setting"]][0].values()), t[1]["where"] != "none"), reverse=True)
    tasks = tasks[:a.limit]
    print(f"{len(cases)} cases, {len(tasks)} solves to run, {a.jobs} at a time -> {a.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:      # (max_tasks_per_child=1 loses workers over time: Python bug, seen Dec 31)
        for n, f in enumerate(cf.as_completed([ex.submit(run_one, t) for t in tasks]), 1):
            r = f.result()
            with open(a.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  [{n}/{len(tasks)}] {r['case']:<44} C_AB={r['AB']:.5f} fF  {r['sec']:.0f} s  {r['peak_gb']:.1f} GB  (total {time.time() - t0:.0f} s)", flush=True)
    summary(cases, G.load(a.out), a)
