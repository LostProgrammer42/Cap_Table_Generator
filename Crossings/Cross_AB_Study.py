#!/usr/bin/env python3
"""Crossings with both wires' sides open at once: the CORNER / CORNERK lines of the crossing table (Dec 28).

pex's crossing model:  C = C0(wA, wB) x fA x fB,  fA = combine(phiA+, phiA-; K) from one wire's sides, fB the same
for the other wire, each measured with the other wire's sides at minimum spacing.  When both wires have open sides
the product falls short (Sky130 ITF stack, two lone met3-met4 minimum wires: FastCap2 0.320 fF, the product 0.218 fF,
-32%; CapBench stack -8%).  The missing part sits at the corners, where an open side of A meets an open side of B,
and only when both gaps there are wide (3s: ~1%, 7s: ~7%, open: ~18% for one corner).  So:
      C = C0 x ( fA fB + sum over the 4 corners  e(gap of that A side, gap of that B side)
                                              x (1 + etaA (phiA(the far A side) - 1)) (1 + etaB (phiB(the far B side) - 1)) )
e from crossings with one corner opened (A+ and B+ at 3s / 7s / open, the rest at minimum spacing); etaA, etaB fitted
on crossings with several sides open.  a table without CORNER lines extracts exactly as before.  Minimum widths, the
crossing table's wire length and solver; phi and K from the crossing table pex reads.

    python3 Crossings/Cross_AB_Study.py --jobs 8                 # solve (Calibrate.py runs it after Interlayer_Gen)
    python3 Crossings/Cross_AB_Study.py --summary --table T.cfg  # fit and per-case errors, old product vs corners
    python3 Crossings/Cross_AB_Study.py --write T.cfg            # add / replace the CORNER lines of each XTABLE in T.cfg
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings")]
import argparse, json, re, sys, time
import concurrent.futures as cf

import Interlayer_Gen as IG

HERE = _os.path.dirname(_os.path.abspath(__file__))
G = IG.G
OUT = G.Stack.result_path("Cross_AB_Study.jsonl", HERE)
COMBOS = {                                   # name: sides that are not at minimum spacing (the rest are)
    "lone":        {"A+": "open", "A-": "open", "B+": "open", "B-": "open"},
    "A2open-B2_3s": {"A+": "open", "A-": "open", "B+": "3s", "B-": "3s"},
    "A2_3s-B2open": {"A+": "3s", "A-": "3s", "B+": "open", "B-": "open"},
    "A2_3s-B2_3s": {"A+": "3s", "A-": "3s", "B+": "3s", "B-": "3s"},
    "A2_7s-B2_7s": {"A+": "7s", "A-": "7s", "B+": "7s", "B-": "7s"},
    "A1open-B1open": {"A+": "open", "B+": "open"},
    "A2open-B1open": {"A+": "open", "A-": "open", "B+": "open"},
    "A1open-B2open": {"A+": "open", "B+": "open", "B-": "open"},
}
CORNER_GAPS = ("3s", "7s", "open")          # one corner (A+ meets B+) opened, the other three sides at minimum spacing
for _ga in CORNER_GAPS:
    for _gb in CORNER_GAPS:
        COMBOS.setdefault(f"C-{_ga}-{_gb}", {"A+": _ga, "B+": _gb})
CASES = {}
for lo, hi in IG.PAIRS:
    for name, sides in COMBOS.items():
        CASES[f"XAB/{lo}-{hi}/{name}"] = IG.mk("cross", lo, hi, sides, Ls=(IG.X_L,))
IG.CASES.update(CASES)                       # Interlayer_Gen's key / run_one find them there


# ------------------------------------------------------------------ the crossing table pex reads
def read_xtables(path):
    """{(lo, hi): dict(K, C0 {(wa, wb): v}, PHI {side: {gap um | 'OPEN': phi at depth 3}})}"""
    T, cur = {}, None
    for line in open(path):
        f = line.split("#", 1)[0].split()
        if not f:
            continue
        if f[0] == "XTABLE":
            cur = T.setdefault((f[1], f[2]), dict(K=None, C0={}, PHI={"A": {}, "B": {}})); continue
        if f[0] in ("END", "PTABLE"):
            cur = None; continue
        if cur is None:
            continue
        if f[0] == "K":
            cur["K"] = float(f[1])
        elif f[0] == "C0" and len(f) == 4:
            cur["C0"][(float(f[1]), float(f[2]))] = float(f[3])
        elif f[0] == "PHI" and (f[2] == "OPEN" or f[3] == "3"):
            cur["PHI"][f[1]]["OPEN" if f[2] == "OPEN" else round(float(f[2]), 4)] = float(f[4])
    return T


def phi_of(t, side, lay, g):
    if g == "s":
        return 1.0
    if g == "open":
        return t["PHI"][side]["OPEN"]
    um = round(IG.gap_um(lay, g), 4)
    rows = t["PHI"][side]
    if um not in rows:
        raise SystemExit(f"crossing table has no PHI {side} row at {um} um (gap {g} on {lay})")
    return rows[um]


OTHER = {"A+": "A-", "A-": "A+", "B+": "B-", "B-": "B+"}
ETA_GRID = [i / 100 for i in range(0, 101)]


def gap_text(lay, g):
    return "OPEN" if g == "open" else f"{IG.gap_um(lay, g):g}"


def fit(res, T):
    """{(lo, hi): dict(extra {(gA, gB): e}, etaA, etaB, rows [(name, solved, product, model)])}  (all as C / C0)"""
    out = {}
    for lo, hi in IG.PAIRS:
        t = T.get((lo, hi))
        if not t or t["K"] is None:
            continue
        c0 = t["C0"].get((IG.LAYERS[lo]["w"], IG.LAYERS[hi]["w"]))
        y = {}
        for name in COMBOS:
            r = res.get(IG.key(f"XAB/{lo}-{hi}/{name}", IG.X_L, ARGS))
            if r is not None and c0:
                y[name] = r["AB"] / c0
        if any(f"C-{ga}-{gb}" not in y for ga in CORNER_GAPS for gb in CORNER_GAPS):
            continue
        pA = lambda g: phi_of(t, "A", lo, g)
        pB = lambda g: phi_of(t, "B", hi, g)
        E = {(ga, gb): y[f"C-{ga}-{gb}"] - pA(ga) * pB(gb) for ga in CORNER_GAPS for gb in CORNER_GAPS}

        def model(sides, ea, eb):
            s = lambda k: sides.get(k, "s")
            prod = IG.combine(pA(s("A+")), pA(s("A-")), t["K"]) * IG.combine(pB(s("B+")), pB(s("B-")), t["K"])
            ex = sum(E.get((s(a), s(b)), 0.0) * (1 + ea * (pA(s(OTHER[a])) - 1)) * (1 + eb * (pB(s(OTHER[b])) - 1))
                     for a in ("A+", "A-") for b in ("B+", "B-"))
            return prod, prod + ex

        multi = [n for n in COMBOS if not n.startswith("C-") and n in y]
        _, ea, eb = min((sum((model(COMBOS[n], ea, eb)[1] / y[n] - 1) ** 2 for n in multi), ea, eb)
                        for ea in ETA_GRID for eb in ETA_GRID) if multi else (0, 0.0, 0.0)
        rows = [(n, y[n]) + model(COMBOS[n], ea, eb) for n in COMBOS if n in y]
        out[(lo, hi)] = dict(extra=E, etaA=ea, etaB=eb, rows=rows)
    return out


def summary(table):
    F = fit(IG.load(ARGS.out), read_xtables(table))
    if not F:
        sys.exit(f"nothing to fit (results {ARGS.out}, table {table})")
    for (lo, hi), f in F.items():
        print(f"== {lo}-{hi}:  CORNERK etaA {f['etaA']:.2f} etaB {f['etaB']:.2f}    (C / C0: solved, the old product, with corners)")
        for n, y, prod, new in f["rows"]:
            print(f"   {n:<15} solved {y:7.3f}   product {prod:7.3f} {100 * (prod / y - 1):+6.1f}%   "
                  f"corners {new:7.3f} {100 * (new / y - 1):+6.1f}%")


def write(path):
    F = fit(IG.load(ARGS.out), read_xtables(path))
    L, cur, n = [], None, 0
    for line in open(path):
        f = line.split()
        if f and f[0] == "XTABLE":
            cur = (f[1], f[2])
        if f and f[0] in ("CORNER", "CORNERK") and cur in F:
            continue                                         # replaced below
        L.append(line)
        if f and f[0] == "K" and cur in F and len(f) == 2:
            lo, hi = cur; fc = F[cur]
            L.append(f"  CORNERK {fc['etaA']:.2f} {fc['etaB']:.2f}    # corners: Cross_AB_Study.py (both wires' sides open)\n")
            for (ga, gb), e in sorted(fc["extra"].items()):
                L.append(f"  CORNER {gap_text(lo, ga)} {gap_text(hi, gb)} {max(0.0, e):.5f}\n")
            n += 1
        if f and f[0] == "END":
            cur = None
    open(path, "w").write("".join(L))
    print(f"  CORNER lines in {n} crossing tables" + ("" if n else " (no Cross_AB_Study results: none written)"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--mesh", type=float, default=0.08)
    ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--pairs", default=None, help="comma list, e.g. met3-met4 (default: every pair)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--table", default=None, help="crossing table to fit against (--summary)")
    ap.add_argument("--write", default=None, metavar="FILE")
    ARGS = ap.parse_args()
    if ARGS.write:
        write(ARGS.write); sys.exit()
    if ARGS.summary:
        summary(ARGS.table or sys.exit("--summary needs --table")); sys.exit()
    done = IG.load(ARGS.out)
    want = set(ARGS.pairs.split(",")) if ARGS.pairs else None
    tasks = [(cid, IG.X_L, ARGS) for cid in CASES if IG.key(cid, IG.X_L, ARGS) not in done
             and (want is None or cid.split("/")[1] in want)]
    tasks = G.Stack.pending(tasks, lambda t: t[0])
    print(f"{len(CASES)} cases, {len(tasks)} solves to run, {ARGS.jobs} at a time -> {ARGS.out}", flush=True)
    if ARGS.list:
        sys.exit()
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, ARGS.jobs)) as ex:
        for n, f in enumerate(cf.as_completed([ex.submit(IG.run_one, t) for t in tasks]), 1):
            r = f.result()
            with open(ARGS.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  [{n}/{len(tasks)}] {r['case']:<34} C_AB={r['AB']:.5f}  {r['sec']:.0f} s  ({time.time() - t0:.0f} s)",
                  flush=True)