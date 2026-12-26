#!/usr/bin/env python3
"""Width study: which width should pex look up when the two facing wires have DIFFERENT widths?

    python3 Width_Study.py --jobs 12          # solve the cases (needs Captable_Gen.jsonl: the equal-width table)
    python3 Width_Study.py --summary          # score the lookup rules
    python3 Width_Study.py --smoke --jobs 8   # coarse, only to see it runs

Same solver setup as Captable_Gen.py (CapBench stack, substrate, planes for the vertical states); A has width wA,
B has width wB.  The "truth" is the per-um C(A,B) of that pair.  Each rule predicts it from the EQUAL-width table
(Captable_Gen.jsonl), interpolating linearly in width, which is what pex would do:
  avg   c(s, (wA + wB) / 2)
  min   c(s, min(wA, wB))
  max   c(s, max(wA, wB))
  mean  (c(s, wA) + c(s, wB)) / 2         each wire's own width, couplings averaged
  geo   sqrt(c(s, wA) * c(s, wB))
Also a few EQUAL widths that are not on the table grid (0.42 on met1; 0.51 on li1; 0.9 on met3), to see how good
linear interpolation in width is (and log-width interpolation, for comparison).
Results: Width_Study.jsonl (same format and key scheme as Captable_Gen.jsonl).
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, json, math, os, sys, time
import concurrent.futures as cf
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Captable_Gen as G

PAIRS = {"met1": ([(0.14, 0.28), (0.14, 0.56), (0.14, 1.12), (0.28, 1.12), (0.56, 1.12)], [0.14, 0.28, 0.56, 1.0],
                  ["NONE", "BOTH"], [0.42]),
         "li1": ([(0.17, 0.68), (0.17, 1.36)], [0.17, 0.34, 1.0], ["NONE", "ABOVE"], [0.51]),
         "met3": ([(0.3, 1.2), (0.3, 2.4)], [0.3, 0.6, 1.0], ["NONE", "BOTH"], [0.9])}


def make_cases():
    C = {}
    for lay, (pairs, sps, sts, eq) in PAIRS.items():
        for s in sps:
            for st in sts:
                for wa, wb in pairs:
                    C[f"{lay}/w{wa:g}+{wb:g}/s{s:g}/{st}"] = dict(layer=lay, w=wa, wB=wb, s=s, state=st)
                for we in eq:
                    C[f"{lay}/w{we:g}/s{s:g}/{st}"] = dict(layer=lay, w=we, s=s, state=st)
    return C


def table_c(tab, lay, s, st, w, log=False):
    """equal-width table value at width w (linear in w, or in log w), clamped to the grid"""
    ws = G.WIDTHS[lay]
    w = min(max(w, ws[0]), ws[-1])
    for a, b in zip(ws, ws[1:]):
        if a <= w <= b:
            ca, cb = tab[f"{lay}/w{a:g}/s{s:g}/{st}"]["c"], tab[f"{lay}/w{b:g}/s{s:g}/{st}"]["c"]
            f = (math.log(w / a) / math.log(b / a)) if log else (w - a) / (b - a)
            return ca + f * (cb - ca)


def summary(args, cases):
    tab = G.per_um(G.make_cases(list(PAIRS)), G.load(args.table), args)
    got = G.per_um(cases, G.load(args.out), args)
    if not got:
        print("nothing solved yet"); return
    rules = {"avg": lambda c, wa, wb, s, st, L: table_c(tab, L, s, st, (wa + wb) / 2),
             "min": lambda c, wa, wb, s, st, L: table_c(tab, L, s, st, min(wa, wb)),
             "max": lambda c, wa, wb, s, st, L: table_c(tab, L, s, st, max(wa, wb)),
             "mean": lambda c, wa, wb, s, st, L: (table_c(tab, L, s, st, wa) + table_c(tab, L, s, st, wb)) / 2,
             "geo": lambda c, wa, wb, s, st, L: math.sqrt(table_c(tab, L, s, st, wa) * table_c(tab, L, s, st, wb))}
    err = {k: [] for k in rules}
    print(f"{'case':<28}{'true':>9}" + "".join(f"{k:>8}" for k in rules) + "   (rule error %)")
    for cid, c in cases.items():
        if "wB" not in c or cid not in got:
            continue
        t = got[cid]["c"]
        row = f"{cid:<28}{t:9.5f}"
        for k, f in rules.items():
            e = f(c, c["w"], c["wB"], c["s"], c["state"], c["layer"]) / t - 1
            err[k].append(e); row += f"{100 * e:+8.1f}"
        print(row)
    print("\nrule    mean|err|   max|err|   mean(signed)")
    for k, e in err.items():
        if e:
            print(f"{k:<6}{100 * sum(map(abs, e)) / len(e):9.2f}%{100 * max(map(abs, e)):10.2f}%{100 * sum(e) / len(e):+12.2f}%")
    print("\nwidth interpolation (equal widths off the grid):   true    linear-in-w   log-w")
    for cid, c in cases.items():
        if "wB" in c or cid not in got:
            continue
        t = got[cid]["c"]
        li = table_c(tab, c["layer"], c["s"], c["state"], c["w"])
        lg = table_c(tab, c["layer"], c["s"], c["state"], c["w"], log=True)
        print(f"  {cid:<28}{t:9.5f}   {100 * (li / t - 1):+6.2f}%     {100 * (lg / t - 1):+6.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--table", default=os.path.join(HERE, "Captable_Gen.jsonl"), help="the equal-width results")
    ap.add_argument("--out", default=None)
    for k, v in (("mesh", 0.08), ("diel-mesh", 0.3), ("margin", 1.0), ("tol", 1e-3)):
        ap.add_argument(f"--{k}", type=float, default=v)
    ap.add_argument("--depth", type=int, default=None)
    args = ap.parse_args()
    args.out = args.out or os.path.join(HERE, "Width_Study_Smoke.jsonl" if args.smoke else "Width_Study.jsonl")
    cases = make_cases()
    if args.summary:
        summary(args, cases); sys.exit()
    done = G.load(args.out)
    tasks = [(cid, c, L, args) for cid, c in cases.items() for L in G.lengths(args)
             if G.key(cid, c, L, args) not in done]
    tasks.sort(key=lambda t: (t[1]["state"] != "NONE", max(t[1]["w"], t[1].get("wB", 0)), t[2]), reverse=True)
    print(f"{len(cases)} cases, {len(tasks)} solves, {args.jobs} at a time -> {args.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, args.jobs)) as ex:
        for n, f in enumerate(cf.as_completed([ex.submit(G.run_one, t) for t in tasks]), 1):
            r = f.result()
            with open(args.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  [{n}/{len(tasks)}] {r['case']:<28} L={r['L']:.2f}  {r['sec']:.0f} s  ({time.time() - t0:.0f} s)", flush=True)
    summary(args, cases)