#!/usr/bin/env python3
"""Stretch ends, surroundings part 2 (new group "ENDCOMBO"; changes no older group, case or table).

End_Env_Study.py measured one surrounding at a time, with the far-side wire only at minimum spacing.  This adds:
  farside 2x / 4x          the wire on the stopping wire's far side at 2x / 4x minimum spacing
                           (both stop r 0.3 / 1.2 / 1.5 / 3, A+4 r 0.3 / 1.2)
  inline kx+farside        a shape past the end (k = 1 / 2 / 4 x min spacing) AND the far-side wire at minimum
                           spacing at once: both stop and A+4, r 0.3 / 1.2.  This checks the rule pex uses to
                           combine two surroundings (multiply the factors), it is not fitted.
Same geometry, solver settings and spacings as End_Env_Study.py.  Then --write makes the v2 end table:
the End_Study.py table + the surroundings factor blocks pex reads (ENDINLINE, ENDFAR).

    cd /home/stavan/PEX_Tool/Cap_Table_Generator
    python3 End_Combo_Study.py --list
    python3 End_Combo_Study.py --jobs 8                     # resumable: End_Combo_Study.jsonl
    python3 End_Combo_Study.py --summary                    # factors + the combination check
    python3 End_Combo_Study.py --write Endtable_Capbench.cfg
Needs End_Study.jsonl and End_Env_Study.jsonl in this folder.

Factors (per layer, spacing, stretch length r 0.3 / 1.2):
  one wire goes on (O > 0): ratio = end in the surroundings / end alone (A+4 cases); pex multiplies its end by it
  both stop (O = 0):        delta = end in the surroundings - end alone (um equivalent); pex adds it
  the end is measured against the per-um value of the same surroundings (isolated c for 'inline'; the far-side
  wire's own c for 'farside', so the lower per-um value with a far-side wire stays out of the end term)
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, json, os, statistics, sys, time
import concurrent.futures as cf

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Captable_Gen as G
import End_Study as E
import End_Env_Study as S

GROUP = "ENDCOMBO"
LAYERS = S.LAYERS
RS = [0.3, 1.2]
OUT = G.Stack.result_path("End_Combo_Study.jsonl", HERE)


def make_cases(layers):
    C = {}
    for lay in layers:
        wm, ms = G.LAYERS[lay]["w"], G.LAYERS[lay]["s"]
        for s in S.spacings(lay):
            base = f"{GROUP}/{lay}/s{s:g}"

            def add(env, name, r, left, right, **kw):
                C[f"{base}/{env}/{name}/r{r:g}"] = dict(layer=lay, s=s, r=r, left=left, right=right, w=wm, env=env, **kw)
            for k in (2.0, 4.0):
                env = f"farside {k:g}x"
                for r in RS:
                    add(env, "stop|stop", r, ("stop", 0), ("stop", 0), farside=True, fargap=round(k * ms, 4))
                    add(env, "A+4|A+4", r, ("A", 4.0), ("A", 4.0), farside=True, fargap=round(k * ms, 4))
                for r in (1.5, 3.0):
                    add(env, "stop|stop", r, ("stop", 0), ("stop", 0), farside=True, fargap=round(k * ms, 4))
            for k in S.DMULT:
                env = f"inline {k:g}x+farside"
                for r in RS:
                    add(env, "stop|stop", r, ("stop", 0), ("stop", 0), inline=round(k * ms, 4), farside=True)
                    add(env, "A+4|A+4", r, ("A", 4.0), ("A", 4.0), inline=round(k * ms, 4), farside=True)
    return C


key = S.key
build = S.build


# ---------------------------------------------------------------- factors
def all_results(args):
    eargs = argparse.Namespace(mesh=args.mesh, diel_mesh=args.diel_mesh, margin=args.margin, depth=args.depth, tol=args.tol)
    out = {}
    for mod, path in ((E, G.Stack.result_path("End_Study.jsonl", HERE)), (S, G.Stack.result_path("End_Env_Study.jsonl", HERE)),
                      (sys.modules[__name__], args.out)):
        res = G.load(path)
        cases = mod.make_cases(mod.LAYERS)
        for cid, c in cases.items():
            k = mod.key(cid, c, eargs)
            if k in res:
                out[cid] = res[k]["AB"]
    return out


class Factors:
    def __init__(self, got):
        self.g = got

    def c(self, pre, lay, s, env=None):
        b = f"{pre}/{lay}/s{s:g}" + (f"/{env}" if env else "")
        v1, v2 = self.g.get(f"{b}/stop|stop/r1.5"), self.g.get(f"{b}/stop|stop/r3")
        return None if v1 is None or v2 is None else (v2 - v1) / 1.5

    def end(self, C, c, r):
        return (C - c * r) / 2 / c

    def iso(self, lay, s, typ, r):
        c = self.c("END", lay, s)
        nm = "A+4|A+4" if typ == "ON" else "stop|stop"
        C = self.g.get(f"END/{lay}/s{s:g}/{nm}/r{r:g}")
        return None if C is None or c is None else self.end(C, c, r)

    def env_end(self, lay, s, env, typ, r):
        """(end in the surroundings, per-um value used); env like 'inline 1x', 'farside', 'farside 2x'"""
        nm = "A+4|A+4" if typ == "ON" else "stop|stop"
        for pre in ("ENDENV", GROUP):
            C = self.g.get(f"{pre}/{lay}/s{s:g}/{env}/{nm}/r{r:g}")
            if C is not None:
                break
        if C is None:
            return None
        if env.startswith("farside"):
            c = self.c(pre, lay, s, env)
        else:
            c = self.c("END", lay, s)
        return None if c is None else self.end(C, c, r)

    def factor(self, lay, s, env, typ, r):
        e, ei = self.env_end(lay, s, env, typ, r), self.iso(lay, s, typ, r)
        if e is None or ei is None:
            return None
        return e / ei if typ == "ON" else e - ei


FAR_ENVS = [(1.0, "farside"), (2.0, "farside 2x"), (4.0, "farside 4x")]
IN_ENVS = [(k, f"inline {k:g}x") for k in S.DMULT]


def write_table(args, path):
    import tempfile
    F = Factors(all_results(args))
    eargs = argparse.Namespace(mesh=args.mesh, diel_mesh=args.diel_mesh, margin=args.margin, depth=args.depth, tol=args.tol)
    tmp = os.path.join(tempfile.mkdtemp(), "v1.cfg")
    E.write_table(E.make_cases(E.LAYERS), G.load(G.Stack.result_path("End_Study.jsonl", HERE)), eargs, tmp)
    out = [open(tmp).read().rstrip("\n"), "",
           "# ---- v2: surroundings of an end (End_Env_Study.py, End_Combo_Study.py) ----",
           "# ENDINLINE: nearest same-layer metal past the end (any net, also the stopping wire's own net after a break),",
           "#   in the band of the wire that stops + the gap; D = its distance in multiples of the layer's minimum spacing.",
           "# ENDFAR: the stopping wire's neighbour on its far side; G = that gap in multiples of the minimum spacing.",
           "# TYPE ON (one wire goes on): the value is a RATIO, pex multiplies the end by it.",
           "# TYPE STOP (both stop):      the value is a DELTA in um equivalent, pex adds it to the end.",
           "# Linear in D / G, spacing and R; below the first row the first row; past the last row the value goes",
           "# linearly to neutral (ratio 1, delta 0) at twice the last row (an assumption: not solved), then stays.",
           "# Two surroundings at once: ratios multiply, deltas add (checked by End_Combo_Study.py --summary).", ""]
    n = 0
    for lay in LAYERS:
        ms = G.LAYERS[lay]["s"]
        for s in S.spacings(lay):
            for kind, envs, tag in (("ENDINLINE", IN_ENVS, "D"), ("ENDFAR", FAR_ENVS, "G")):
                for typ in ("ON", "STOP"):
                    rows = []
                    for k, env in envs:
                        vals = [F.factor(lay, s, env, typ, r) for r in RS]
                        if None in vals:
                            continue
                        rows.append(f"  {tag} {k:<4g}" + " ".join(f"{v:>9.5f}" for v in vals))
                    if not rows:
                        continue
                    out.append(f"{kind} {lay} SPACING {s:g} MINSP {ms:g} TYPE {typ}")
                    out.append("  R      " + " ".join(f"{r:>9g}" for r in RS))
                    out += rows
                    out.append("END")
                    n += 1
    open(path, "w").write("\n".join(out) + "\n")
    print(f"wrote {path} (v1 end table + {n} factor blocks)")


def summary(args):
    F = Factors(all_results(args))
    P = []
    P.append("Factors (TYPE ON: ratio of the end term that survives; TYPE STOP: delta, um equivalent), r 0.3 / 1.2")
    for lay in LAYERS:
        P.append(f"\n===== {lay}")
        for s in S.spacings(lay):
            line = []
            for k, env in IN_ENVS + FAR_ENVS:
                v = [F.factor(lay, s, env, "ON", r) for r in RS]
                if None not in v:
                    line.append(f"{env}: {v[0]:.2f}/{v[1]:.2f}")
            P.append(f"  s {s:<6g} ON   " + "  ".join(line))
            line = []
            for k, env in IN_ENVS + FAR_ENVS:
                v = [F.factor(lay, s, env, "STOP", r) for r in RS]
                if None not in v:
                    line.append(f"{env}: {v[0]:+.3f}/{v[1]:+.3f}")
            P.append(f"  s {s:<6g} STOP " + "  ".join(line))
    # combination check: end with inline + farside, predicted by three rules from the single factors
    P.append("\nCombination check (inline k x + farside at min spacing): end measured vs end predicted from the two "
             "single factors; error in % of the pair's total C.  pex uses 'stronger only'.")
    RULES = (("stack (ratios multiplied / deltas added)", lambda ei, fi, ff, on: ei * fi * ff if on else ei + fi + ff),
             ("stronger only  [pex]", lambda ei, fi, ff, on: ei * min(fi, ff) if on else ei + min(fi, ff)),
             ("stronger + half the weaker", lambda ei, fi, ff, on: ei * min(fi, ff) * (1 - (1 - max(fi, ff)) / 2)
              if on else ei + min(fi, ff) + max(fi, ff) / 2))
    errs = {}
    for lay in LAYERS:
        for s in S.spacings(lay):
            cf_ = F.c("ENDENV", lay, s, "farside")
            for k, env in IN_ENVS:
                for typ in ("ON", "STOP"):
                    for r in RS:
                        nm = "A+4|A+4" if typ == "ON" else "stop|stop"
                        C = F.g.get(f"{GROUP}/{lay}/s{s:g}/{env}+farside/{nm}/r{r:g}")
                        ei = F.iso(lay, s, typ, r)
                        fi, ff = F.factor(lay, s, env, typ, r), F.factor(lay, s, "farside", typ, r)
                        if None in (C, ei, fi, ff, cf_):
                            continue
                        es = []
                        for name, fn in RULES:
                            err = 100 * ((cf_ * r + 2 * cf_ * fn(ei, fi, ff, typ == "ON")) / C - 1)
                            errs.setdefault((name, typ), []).append(err)
                            es.append(f"{err:+6.1f}%")
                        P.append(f"  {lay:5s} s {s:<5g} {env:10s} {typ:4s} r {r:<4g} C {C:.5f}   stack {es[0]}  "
                                 f"stronger {es[1]}  +half {es[2]}")
    P.append("")
    for name, _ in RULES:
        for typ in ("ON", "STOP"):
            e = errs.get((name, typ))
            if e:
                P.append(f"  {name:40s} {typ:4s} n={len(e):3d}  median {statistics.median(e):+6.1f}%  "
                         f"max |err| {max(abs(x) for x in e):5.1f}%")
    return "\n".join(P)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", default=",".join(LAYERS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--write", default=None)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--mesh", type=float, default=0.08); ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--margin", type=float, default=1.0); ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()
    lays = [l for l in args.layers.split(",") if l]
    cases = make_cases(lays)
    if args.list:
        print(f"{len(cases)} cases = {len(cases)} solves ({', '.join(lays)})"); sys.exit()
    if args.write:
        write_table(args, args.write); sys.exit()
    if args.summary:
        txt = summary(args)
        print(txt)
        open(G.Stack.result_path("End_Combo_Study_Summary.txt", HERE), "w").write(txt + "\n")
        sys.exit()
    res = G.load(args.out)
    tasks = [(cid, c, args) for cid, c in cases.items() if key(cid, c, args) not in res]
    tasks = G.Stack.pending(tasks, lambda t: t[0])
    print(f"{len(cases)} cases, {len(tasks)} solves to run, {args.jobs} at a time -> {args.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, args.jobs)) as ex:
        futs = [ex.submit(S.run_one, tk) for tk in tasks]
        for n, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            r["case"] = r["case"]
            with open(args.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  [{n}/{len(tasks)}] {r['case']:<52} C_AB={r['AB']:.5f} fF  {r['sec']:.0f} s"
                  f"   ({time.time() - t0:.0f} s elapsed)", flush=True)