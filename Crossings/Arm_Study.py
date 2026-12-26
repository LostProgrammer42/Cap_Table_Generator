#!/usr/bin/env python3
"""Arm-length study for crossings (new group "ARM"; changes no older group, case or table).

Why: the cut-out study (Cutout_Study.py) showed that a real crossing's coupling depends strongly on how far the two
wires run on past it (their "arms").  The table's crossings always have ~4 um arms; real wires in CapBench stop after
1-3 um, which alone made pex ~1.5x too high.  A wire that ENDS at the crossing (a T or L shape) is the same thing
with an arm of 0, so T and L are part of this study.

    cd /home/stavan/PEX_Tool/Cap_Table_Generator
    python3 Arm_Study.py --list                    # cases and solve count
    python3 Arm_Study.py --jobs 8                  # solve everything not solved yet (resumable: Arm_Study.jsonl)
    python3 Arm_Study.py --pairs met1-met2 --jobs 8
    python3 Arm_Study.py --summary
    python3 Arm_Study.py --write Interlayer_Arm_Capbench.cfg     # the arm table pex reads (INTERLAYER_ARM_FILE)

Geometry: exactly the table's crossing (Interlayer_Study.build, as Interlayer_Gen.py makes it): A on the lower layer
along x, B on the upper layer along y, crossing at the origin, 8 um wires, graded substrate, 2 um margin, CapBench
stack.  Then the wires are cut:
  an ARM is measured from the edge of the crossing area (A's arms from x = +-wB/2, B's from y = +-wA/2).
  "ref" = the table's own arm (the wire runs to +-4 um from the centre, i.e. 4 - w_other/2 from the edge).
  0 = the wire ends flush with the crossing area.
  A wire's two arms are written (minus side / plus side).
Environments (the same-layer neighbours of both wires):
  open      no neighbours (the table's all-open case)
  min-full  3 neighbours at minimum spacing on every side (the table's C0 case); neighbours keep their full 8 um
  min-cut   the same neighbours, but each wire's neighbours are cut to that wire's own length (they end where it ends)
Cases per layer pair (all at minimum widths) and per environment:
  ref                     both wires at ref (the table point itself)
  A sym a/a, A one a/ref  wire A's arms changed (B at ref): both arms a, or one arm a and the other ref (T shape at a=0)
  A pair x/y              a few unequal pairs, to test whether a wire's two arms multiply
  the same three for B
  both                    both wires short at once, incl. the L (A 0/ref, B 0/ref), to test whether A and B multiply
Results: factor alpha = C(case) / C(ref, same environment).
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, os, statistics, sys, time, types
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Captable_Gen as G
import Interlayer_Study as IS
import Interlayer_Gen as IG

LAYERS, MEDIA, SUB_Z = G.LAYERS, G.MEDIA, G.SUB_Z
PAIRS = IG.PAIRS
X_L = IG.X_L                                    # 8 um wires, as the table
ARMS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)      # plus "ref"
PAIR_CHECKS = ((0.0, 1.0), (0.5, 2.0), (0.25, 3.0), (1.0, 1.5))
BOTH = (((1.0, 1.0), (1.0, 1.0)), ((0.0, "ref"), (0.0, "ref")), ((0.5, 0.5), (2.0, 2.0)),
        ((0.0, "ref"), (1.0, 1.0)), ((2.0, 2.0), (0.0, "ref")), ((1.5, 1.5), (1.5, 1.5)))
ENVS = ("open", "min-full", "min-cut")
VERSION = 1


def base_case(lo, hi, env):
    if env == "open":
        return IG.mk("cross", lo, hi, {"A+": "open", "A-": "open", "B+": "open", "B-": "open"})
    return IG.mk("cross", lo, hi, {})                 # all four sides at minimum spacing, depth 3 (C0)


def make_cases():
    C = {}
    for lo, hi in PAIRS:
        for env in ENVS:
            t = f"ARM/{lo}-{hi}/{env}"
            R = ("ref", "ref")
            C[f"{t}/ref"] = dict(lo=lo, hi=hi, env=env, A=R, B=R)
            for w in ("A", "B"):
                o = "B" if w == "A" else "A"
                for a in ARMS:
                    C[f"{t}/{w} sym {a:g}/{a:g}"] = dict(lo=lo, hi=hi, env=env, **{w: (a, a), o: R})
                    C[f"{t}/{w} one {a:g}/ref"] = dict(lo=lo, hi=hi, env=env, **{w: (a, "ref"), o: R})
                for x, y in PAIR_CHECKS:
                    C[f"{t}/{w} pair {x:g}/{y:g}"] = dict(lo=lo, hi=hi, env=env, **{w: (x, y), o: R})
            for A, B in BOTH:
                f = lambda p: "/".join(v if v == "ref" else f"{v:g}" for v in p)
                C[f"{t}/both A {f(A)} B {f(B)}"] = dict(lo=lo, hi=hi, env=env, A=A, B=B)
    return C


CASES = make_cases()


def build(c, mesh):
    lo, hi = c["lo"], c["hi"]
    case = base_case(lo, hi, c["env"])
    win, conds = IS.build(case, X_L, mesh)
    wA, wB = case["wA"], case["wB"]
    zA, zB = LAYERS[lo]["z"], LAYERS[hi]["z"]

    def span(arms, w_other):
        m = -X_L / 2 if arms[0] == "ref" else -(w_other / 2 + arms[0])
        p = X_L / 2 if arms[1] == "ref" else (w_other / 2 + arms[1])
        return m, p

    ax1, ax2 = span(c["A"], wB)                      # A runs along x
    by1, by2 = span(c["B"], wA)                      # B runs along y
    (lo3, hi3, md), = conds["A"]
    conds["A"] = [([ax1, lo3[1], lo3[2]], [ax2, hi3[1], hi3[2]], md)]
    (lo3, hi3, md), = conds["B"]
    conds["B"] = [([lo3[0], by1, lo3[2]], [hi3[0], by2, hi3[2]], md)]
    if c["env"] == "min-cut" and "ENV" in conds:
        env = []
        for lo3, hi3, md in conds["ENV"]:
            if abs(lo3[2] - zA) < 1e-9:              # A's neighbours (along x): end where A ends
                env.append(([ax1, lo3[1], lo3[2]], [ax2, hi3[1], hi3[2]], md))
            elif abs(lo3[2] - zB) < 1e-9:            # B's neighbours (along y)
                env.append(([lo3[0], by1, lo3[2]], [hi3[0], by2, hi3[2]], md))
            else:
                env.append((lo3, hi3, md))
        conds["ENV"] = env
    return win, conds


def settings(a):
    return types.SimpleNamespace(mesh=a.mesh, diel_mesh=a.diel_mesh, margin=1.0, depth=None, tol=1e-3, uniform=None)


def key(cid, a):
    blob = json.dumps([VERSION, CASES[cid], X_L, a.mesh, a.diel_mesh, MEDIA, LAYERS, SUB_Z, IS.MARGIN], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def run_one(task):
    cid, a = task
    import Fc_Cap3d as F
    st = settings(a)
    win, conds = build(CASES[cid], st.mesh)
    t0 = time.time()
    p, _, _ = F.build_geometry(win, MEDIA, conds, st, cid.replace("/", "_").replace(" ", "_"))
    C = np.array(p.solve()) * 1e9
    n = [x.split("%")[0] for x in p.conductors()]
    return dict(case=cid, key=key(cid, a), AB=float(-C[n.index("A"), n.index("B")]), sec=time.time() - t0)


def load(path):
    out = {}
    if os.path.exists(path):
        for l in open(path):
            if l.strip():
                r = json.loads(l); out[r["key"]] = r
    return out


# ------------------------------------------------------------------ summary
def summary(a, pairs):
    res = load(a.out)
    v = {cid: res[key(cid, a)]["AB"] for cid in CASES if key(cid, a) in res}
    print(f"{len(v)} / {len(CASES)} solves done.  alpha = C / C(ref, same environment).\n")
    fmt = lambda x: f"{x:6.3f}" if x is not None else f"{'-':>6}"
    for lo, hi in pairs:
        for w in ("A", "B"):
            lay = lo if w == "A" else hi
            print(f"== {lo}-{hi}: wire {w} ({lay}) arms changed, the other wire at ref")
            print(f"   {'arm a':>8} " + "".join(f"{e + ' sym':>14}{e + ' one':>14}" for e in ENVS))
            for arm in ARMS:
                row = f"   {arm:8g} "
                for env in ENVS:
                    t = f"ARM/{lo}-{hi}/{env}"
                    ref = v.get(f"{t}/ref")
                    s, o = v.get(f"{t}/{w} sym {arm:g}/{arm:g}"), v.get(f"{t}/{w} one {arm:g}/ref")
                    row += f"{fmt(s / ref if s and ref else None):>14}{fmt(o / ref if o and ref else None):>14}"
                print(row)
            # do a wire's two arms multiply?  alpha(x, y) vs alpha1(x) * alpha1(y), alpha1(a) = alpha(a, ref)
            errs = {}
            for env in ENVS:
                t = f"ARM/{lo}-{hi}/{env}"
                ref = v.get(f"{t}/ref")
                one = lambda q: v.get(f"{t}/{w} one {q:g}/ref")
                e = []
                for x, y in [(q, q) for q in ARMS] + list(PAIR_CHECKS):
                    c = v.get(f"{t}/{w} sym {x:g}/{y:g}" if x == y else f"{t}/{w} pair {x:g}/{y:g}")
                    if c and ref and one(x) and one(y):
                        e.append(100 * ((one(x) / ref) * (one(y) / ref) / (c / ref) - 1))
                if e:
                    errs[env] = e
            if errs:
                print("   product of the two arms vs solved:  " + "   ".join(
                    f"{env} max {max(abs(x) for x in e):.1f}% (median {statistics.median(e):+.1f}%)"
                    for env, e in errs.items()))
            print()
        print(f"== {lo}-{hi}: both wires short at once (A and B multiplied vs solved)")
        for A, B in BOTH:
            f = lambda p: "/".join(q if q == "ref" else f"{q:g}" for q in p)
            row = f"   A {f(A):>9}  B {f(B):>9}  "
            for env in ENVS:
                t = f"ARM/{lo}-{hi}/{env}"
                ref, c = v.get(f"{t}/ref"), v.get(f"{t}/both A {f(A)} B {f(B)}")

                def single(w, p):
                    if p == ("ref", "ref"):
                        return 1.0
                    if p[1] == "ref":
                        x = v.get(f"{t}/{w} one {p[0]:g}/ref")
                    elif p[0] == p[1]:
                        x = v.get(f"{t}/{w} sym {p[0]:g}/{p[1]:g}")
                    else:
                        x = v.get(f"{t}/{w} pair {p[0]:g}/{p[1]:g}")
                    return x / ref if x and ref else None
                sa, sb = single("A", A), single("B", B)
                if c and ref and sa and sb:
                    row += f"  {env}: solved {c / ref:5.3f} product {sa * sb:5.3f} ({100 * (sa * sb / (c / ref) - 1):+5.1f}%)"
                else:
                    row += f"  {env}: -"
            print(row)
        print()
    print("Reading it: 'sym' = both arms of that wire at a; 'one' = one arm at a, the other at ref (a = 0 is a T).\n"
          "If the 'product' columns stay within a few %, a per-arm factor alpha1(arm) is enough for pex:\n"
          "C = C_table * alpha1(A-) * alpha1(A+) * alpha1(B-) * alpha1(B+), from the environment closest to the real one.")


# ------------------------------------------------------------------ table for pex
ENV_TAG = {"open": "OPEN", "min-full": "FULL", "min-cut": "CUT"}


def wire_alpha(xs, one, sym, x, y):
    """a wire's factor from its two arms (the model pex uses): exact on the solved diagonal (both arms equal) and
    edge (one arm at ref); in between, linear in the longer arm's loss h = 1 - one(arm)"""
    x, y = min(x, y), max(x, y)
    o, s = (lambda a: interp(xs, one, a)), (lambda a: interp(xs, sym, a))
    hx, hy = 1 - o(x), 1 - o(y)
    if hx <= 1e-12:
        return 1.0
    return s(x) + (o(x) - s(x)) * (hx - hy) / hx


def interp(xs, ys, x):
    if x >= xs[-1]:
        return ys[-1]
    if x <= xs[0]:
        return ys[0]
    for i in range(len(xs) - 1):
        if x <= xs[i + 1]:
            f = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + f * (ys[i + 1] - ys[i])


def curves(v, lo, hi, env, w):
    t = f"ARM/{lo}-{hi}/{env}"
    ref = v[f"{t}/ref"]
    other = LAYERS[hi]["w"] if w == "A" else LAYERS[lo]["w"]
    xs = list(ARMS) + [X_L / 2 - other / 2]
    one = [v[f"{t}/{w} one {a:g}/ref"] / ref for a in ARMS] + [1.0]
    sym = [v[f"{t}/{w} sym {a:g}/{a:g}"] / ref for a in ARMS] + [1.0]
    return xs, one, sym


def fit_k(v, env, pairs):
    """across the two wires: alpha = combine(alphaA, alphaB; k), k = k0 + k1 * sA * sB, s = how evenly a wire's
    two arms are shortened (min loss / max loss: 0 for a T end, 1 for both arms equal).  Least squares over the
    "both" cases of all layer pairs."""
    X, Y, rows = [], [], []
    for lo, hi in pairs:
        t = f"ARM/{lo}-{hi}/{env}"
        ref = v[f"{t}/ref"]
        for A, B in BOTH:
            f = lambda p: "/".join(q if q == "ref" else f"{q:g}" for q in p)
            sol = v[f"{t}/both A {f(A)} B {f(B)}"] / ref
            al, ss = [], []
            for w, arms in (("A", A), ("B", B)):
                xs, one, sym = curves(v, lo, hi, env, w)
                a2 = [xs[-1] if q == "ref" else q for q in arms]
                al.append(wire_alpha(xs, one, sym, *a2))
                h = sorted(1 - interp(xs, one, q) for q in a2)
                ss.append(h[0] / h[1] if h[1] > 1e-12 else 0.0)
            ab = (al[0] - 1) * (al[1] - 1)
            X.append([ab, ab * ss[0] * ss[1]]); Y.append(sol - (al[0] + al[1] - 1))
            rows.append((lo, hi, A, B, al, ss, sol))
    k0, k1 = np.linalg.lstsq(np.array(X), np.array(Y), rcond=None)[0]
    errs = []
    for (lo, hi, A, B, al, ss, sol), (ab, abs_) in zip(rows, X):
        errs.append(100 * ((al[0] + al[1] - 1 + k0 * ab + k1 * abs_) / sol - 1))
    return float(k0), float(k1), errs


def check_wire(v, env, pairs):
    errs = []
    for lo, hi in pairs:
        t = f"ARM/{lo}-{hi}/{env}"
        ref = v[f"{t}/ref"]
        for w in ("A", "B"):
            xs, one, sym = curves(v, lo, hi, env, w)
            for x, y in PAIR_CHECKS:
                sol = v[f"{t}/{w} pair {x:g}/{y:g}"] / ref
                errs.append(100 * (wire_alpha(xs, one, sym, x, y) / sol - 1))
    return errs


def write(path, a):
    res = load(a.out)
    v = {cid: res[key(cid, a)]["AB"] for cid in CASES if key(cid, a) in res}
    missing = [cid for cid in CASES if cid not in v]
    if missing:
        sys.exit(f"{len(missing)} solves missing (e.g. {missing[0]}); run the study first")
    K = {env: fit_k(v, env, PAIRS) for env in ENVS}
    W = {env: check_wire(v, env, PAIRS) for env in ENVS}
    with open(path, "w") as f:
        f.write("# Crossing arm factors (Cap_Table_Generator/Crossings/Arm_Study.py --write).  Read by pex: INTERLAYER_ARM_FILE.\n"
                "# An ARM is how far a wire's metal runs on past the crossing area (um, from the area's edge).  The\n"
                "# crossing table's wires run to +-HALF um from the centre (arm = HALF - w_other/2 = 'ref', factor 1).\n"
                "# Per wire (A = lower layer, B = upper) and per neighbour setting (OPEN: none; FULL: minimum-spaced\n"
                "# neighbours that run on past the wire's end; CUT: neighbours that end where the wire ends):\n"
                "#   ONE  <A|B> <env> <arm> <alpha>   one arm at <arm>, the other at ref (arm 0 = the wire ends at the crossing)\n"
                "#   SYM  <A|B> <env> <arm> <alpha>   both arms at <arm>\n"
                "# A wire with arms x <= y:  alpha = SYM(x) + (ONE(x) - SYM(x)) * (h(x) - h(y)) / h(x),  h = 1 - ONE.\n"
                "# Both wires: alpha = 1 + a + b + k*a*b (a = alphaA - 1, b = alphaB - 1),  k = K0 + K1*sA*sB,\n"
                "#   s = (smaller arm loss) / (larger arm loss) of that wire.  K lines: K <env> <K0> <K1>.\n"
                "# Solved at minimum widths; applied to every width.\n")
        for env in ENVS:
            k0, k1, e = K[env]
            f.write(f"# fit {env}: one wire, unequal arms: max {max(abs(x) for x in W[env]):.1f}%;  both wires: "
                    f"max {max(abs(x) for x in e):.1f}%, median {statistics.median(e):+.1f}%\n")
        for lo, hi in PAIRS:
            f.write(f"\nARMTABLE {lo} {hi}\nHALF {X_L / 2:g}\n")
            for env in ENVS:
                f.write(f"K {ENV_TAG[env]} {K[env][0]:.4f} {K[env][1]:.4f}\n")
            for env in ENVS:
                for w in ("A", "B"):
                    xs, one, sym = curves(v, lo, hi, env, w)
                    for arm, o, s in zip(ARMS, one, sym):
                        f.write(f"ONE {w} {ENV_TAG[env]} {arm:g} {o:.5f}\n")
                        f.write(f"SYM {w} {ENV_TAG[env]} {arm:g} {s:.5f}\n")
            f.write("END\n")
    print(f"wrote {path}")
    for env in ENVS:
        k0, k1, e = K[env]
        print(f"   {env:8s} K0 {k0:.3f} K1 {k1:.3f}   one wire unequal arms max {max(abs(x) for x in W[env]):.1f}%   "
              f"both wires max {max(abs(x) for x in e):.1f}% median {statistics.median(e):+.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--pairs", default=None, help="comma list, e.g. li1-met1,met1-met2")
    ap.add_argument("--envs", default=None, help="comma list of open,min-full,min-cut")
    ap.add_argument("--mesh", type=float, default=0.08)
    ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--out", default=G.Stack.result_path("Arm_Study.jsonl", HERE))
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--write", default=None, metavar="FILE", help="write the arm table for pex")
    a = ap.parse_args()
    pairs = [p for p in PAIRS if not a.pairs or f"{p[0]}-{p[1]}" in a.pairs.split(",")]
    envs = a.envs.split(",") if a.envs else ENVS
    sel = [cid for cid, c in CASES.items() if (c["lo"], c["hi"]) in pairs and c["env"] in envs]
    if a.summary:
        summary(a, pairs); sys.exit()
    if a.write:
        write(a.write, a); sys.exit()
    done = load(a.out)
    todo = [cid for cid in sel if key(cid, a) not in done]
    todo = G.Stack.pending(todo, lambda cid: cid)
    if a.list:
        for cid in sel:
            print(("   done  " if key(cid, a) in done else "         ") + cid)
        print(f"{len(sel)} cases, {len(todo)} to solve"); sys.exit()
    print(f"{len(todo)} solves to do ({len(sel) - len(todo)} already in {a.out}), {a.jobs} at a time", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        futs = {ex.submit(run_one, (cid, a)): cid for cid in todo}
        for i, f in enumerate(cf.as_completed(futs), 1):
            cid = futs[f]
            try:
                r = f.result()
            except Exception as e:
                print(f"   FAILED {cid}: {e}", flush=True); continue
            with open(a.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"   [{i}/{len(todo)}] {cid:45s} {r['AB']:.5f} fF  ({r['sec']:.0f} s)", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")