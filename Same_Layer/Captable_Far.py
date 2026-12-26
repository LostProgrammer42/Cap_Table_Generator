#!/usr/bin/env python3
"""Same-layer coupling at WIDER spacings (stack file FAR_SPACINGS; CapBench: 1.5 and 2.0 um).  New group "FAR" -- the
Captable_Gen.py cases are not changed or re-solved; this only adds spacing rows to every curve (every CAPTABLE layer,
every width, every vertical state), plus the FAR_ONLY layers (wide-rule top layers: CapBench met5 at 1.6 / 2.0 um).

Why (Dec 18 same-layer diagnosis): pex looks only HALO = 1.0 um sideways, so same-layer pairs facing each other
1-2 um apart get nothing; they hold ~1.6% of RWCap's coupling.  With these rows pex can use HALO 2.0.

    cd /home/stavan/PEX_Tool/Cap_Table_Generator
    python3 Captable_Far.py --list
    python3 Captable_Far.py --jobs 8                 # solve (resumable: Captable_Far.jsonl)
    python3 Captable_Far.py --summary                # the new rows next to the old 1.0 um row
    python3 Captable_Far.py --write Captable_Capbench.cfg
        # = Captable_Gen.py's table (from Captable_Gen.jsonl, unchanged) + the 1.5 / 2.0 rows

Geometry, solver settings, per-um method (lengths 1.5 / 3 um): exactly Captable_Gen.py's (same build(), run_one()).
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, json, os, sys, time
import concurrent.futures as cf

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Captable_Gen as G

FAR = G.STACK.FAR_SPACINGS                 # CapBench: 1.5, 2.0
LAYERS = G.STACK.CAPTABLE_LAYERS
# FAR_ONLY layers (CapBench: met5, never generated before -- its minimum spacing 1.6 um was beyond HALO 1.0 and the
# table had a parallel-plate placeholder).  HALO 2.0 reaches it, so its real rows are solved here: 1.6 and 2.0 um.
FAR_ONLY = G.STACK.FAR_ONLY


def num(v):
    """a spacing as the summary prints it: 1.0, 1.5, 2.0 (one decimal) or all the digits it needs"""
    return f"{v:.1f}" if abs(v * 10 - round(v * 10)) < 1e-9 else f"{v:g}"
OUT = G.Stack.result_path("Captable_Far.jsonl", HERE)


def make_cases():
    C = {}
    for lay in LAYERS:
        for w in G.WIDTHS[lay]:
            for s in FAR:
                for st in G.states_for(lay):
                    C[f"{lay}/w{w:g}/s{s:g}/{st}"] = dict(layer=lay, w=w, s=s, state=st)
    for lay, spacings in FAR_ONLY.items():
        for w in G.WIDTHS[lay]:
            for s in spacings:
                for st in G.states_for(lay):
                    C[f"{lay}/w{w:g}/s{s:g}/{st}"] = dict(layer=lay, w=w, s=s, state=st)
    return C


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--write", default=None)
    ap.add_argument("--base", default=G.Stack.result_path("Captable_Gen.jsonl", HERE), help="Captable_Gen.py results")
    ap.add_argument("--out", default=OUT)
    # solver settings: Captable_Gen.py's defaults (do not change them, or the rows will not match the table)
    ap.add_argument("--mesh", type=float, default=0.08); ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--margin", type=float, default=1.0); ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args(); args.smoke = False; args.width_any = False
    cases = make_cases()
    if args.list:
        for lay in LAYERS:
            print(f"{lay:<5} widths {G.WIDTHS[lay]}  spacings {FAR}  states {G.states_for(lay)}")
        for lay, spacings in FAR_ONLY.items():
            print(f"{lay:<5} widths {G.WIDTHS[lay]}  spacings {spacings}  states {G.states_for(lay)}  (first real {lay} curves)")
        print(f"{len(cases)} cases, {2 * len(cases)} solves"); sys.exit()
    res = G.load(args.out)
    if args.summary or args.write:
        base = G.load(args.base)
        if not base:
            sys.exit(f"no Captable_Gen results in {args.base}")
        allres = {**base, **res}
        old = G.make_cases(LAYERS)
        last = {lay: G.SPACINGS[lay][-1] for lay in LAYERS}  # the main grid's widest row (CapBench: 1.0 um)
        for lay in LAYERS:                                  # this process only: old rows + the new ones
            G.SPACINGS[lay] = sorted(set(G.SPACINGS[lay]) | set(FAR))
        for lay, spacings in FAR_ONLY.items():
            G.SPACINGS[lay] = list(spacings)
        allc = {**old, **cases}
        if args.summary:
            pu = G.per_um(allc, allres, args)
            print(f"FAR rows solved: {sum(1 for c in cases if c in pu)} of {len(cases)}  (fF/um; ratio to the "
                  f"{'/'.join(sorted({num(v) for v in last.values()}))} um row)")
            bad = 0
            for lay in LAYERS:
                for w in G.WIDTHS[lay]:
                    for st in G.states_for(lay):
                        sp = (last[lay],) + tuple(FAR)
                        r = [pu.get(f"{lay}/w{w:g}/s{s:g}/{st}", {}).get("c") for s in sp]
                        if None in r:
                            continue
                        mono = all(a > b for a, b in zip(r, r[1:])) and r[-1] > 0
                        bad += not mono
                        print(f"  {lay:<5} w {w:<5g} {st:<6} {num(sp[0])}: {r[0]:.5f}"
                              + "".join(f"   {num(s)}: {c:.5f} ({c/r[0]:.3f})" for s, c in zip(sp[1:], r[1:]))
                              + ("" if mono else "   <-- NOT DECREASING"))
            for lay, spacings in FAR_ONLY.items():
                for w in G.WIDTHS[lay]:
                    for st in G.states_for(lay):
                        r = [pu.get(f"{lay}/w{w:g}/s{s:g}/{st}", {}).get("c") for s in spacings]
                        if None not in r:
                            bad += not (all(a > b for a, b in zip(r, r[1:])) and r[-1] > 0)
                            print(f"  {lay:<5} w {w:<5g} {st:<6} " + "   ".join(f"{num(s)}: {c:.5f}" for s, c in zip(spacings, r)))
            print(f"curves not decreasing: {bad}")
        else:
            G.write(allc, allres, args)
        sys.exit()
    tasks = [(cid, c, L, args) for cid, c in cases.items() for L in G.lengths(args)
             if G.key(cid, c, L, args) not in res]
    tasks = G.Stack.pending(tasks, lambda t: t[0])
    tasks.sort(key=lambda t: (t[1]["state"] == "BOTH", t[1]["state"] != "NONE", t[1]["w"], t[2]), reverse=True)
    print(f"{len(cases)} cases, {len(tasks)} solves to run, {args.jobs} at a time -> {args.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, args.jobs)) as ex:
        futs = [ex.submit(G.run_one, tk) for tk in tasks]
        for n, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            with open(args.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  [{n}/{len(tasks)}] {r['case']:<26} L={r['L']:.2f}  C_AB={r['AB']:.5f} fF  "
                  f"{r['sec']:.0f} s   ({time.time() - t0:.0f} s elapsed)", flush=True)