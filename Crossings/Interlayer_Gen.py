#!/usr/bin/env python3
"""Inter-layer coupling table generator (CapBench / Sky130HD stack).  Solves with FastCap2 and writes the table.

    python3 Interlayer_Gen.py --list                         # cases and solves
    python3 Interlayer_Gen.py --jobs 4                       # solve everything not solved yet (resumable)
    python3 Interlayer_Gen.py --kind par --jobs 6            # only parallel runs (cheap); --kind cross for crossings
    python3 Interlayer_Gen.py --pairs met1-met2 --jobs 4     # one layer pair
    python3 Interlayer_Gen.py --summary                      # checks: length convergence, width check, k fits
    python3 Interlayer_Gen.py --write Interlayer_Capbench.cfg

Model (from Interlayer_Study.py groups S / Q / Z, decisions doc "Inter-layer table structure"):
  Each wire has two SIDES on its own layer; a side is described by its nearest edge gap g (or OPEN) and its DEPTH
  (how many wires continue in a row, the first at gap g, the rest at minimum pitch behind it).
  Two side factors f1, f2 of one unit combine as  combine(f1, f2; k) = 1 + a + b + k*a*b,  a = f1 - 1, b = f2 - 1.

  CROSSING (orthogonal wires on adjacent layers; A on the lower layer, B on the upper), C in fF per crossing:
     C = C0(wA, wB) * combine(phiA(g_A+, depth), phiA(g_A-, depth); kX) * combine(phiB(..), phiB(..); kX)
     C0 = all four sides at minimum spacing, depth 3.  phi = 1 at (min spacing, depth 3).
  PARALLEL (same direction on adjacent layers; lateral edge gap e, negative = overlapping), fF per um of run:
     C = C0(e, wA, wB) * combine(psi_toward(gA, gB), psi_away(gA, gB); kP)
     "toward" = the direction from A to B (the side of A that faces B and the matching side of B), "away" = the
     other.  At full overlap (B centred over A) both directions are the same table.  psi = 1 when all four
     neighbours are at minimum spacing.  psi is solved at minimum widths at e = full overlap, 0.25 and 1.0 um and
     applied to all widths (interpolate in e; checked by --summary only for the crossing phi).

Lengths: crossings at 8 um (C0 also at 10 um, convergence check); parallel per um from 1.5 and 3 um.
Results: Interlayer_Gen.jsonl (one line per solve; safe to stop and rerun).
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, math, os, sys, time, types
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Captable_Gen as G
import Interlayer_Study as IS

LAYERS, ORDER, MEDIA, SUB_Z = G.LAYERS, G.ORDER, G.MEDIA, G.SUB_Z
PAIRS = G.STACK.INTERLAYER_PAIRS                      # stack file INTERLAYER_PAIRS (CapBench: li1-met1 .. met3-met4)
DEPTH_REF = 3

# crossing axes
X_WIDTHS = (1, 2, 4)                                   # multiples of the minimum width, for C0
X_GAPS = (("s", 1), ("3s", 3), ("7s", 7), ("1.5um", None, 1.5), ("2.5um", None, 2.5))
X_DEPTHS = {"s": (1, 2, 3, 6, 9), "3s": (1, 3, 6), "7s": (1, 3, 6), "1.5um": (1, 3), "2.5um": (1, 3)}
X_L, X_L_CHECK = 8.0, 10.0
# parallel axes
P_GAPS = (("s", 1), ("3s", 3), ("7s", 7), ("2.5um", None, 2.5))
P_E_C0 = ("full", "half", 0.0, 0.25, 0.5, 1.0)       # lateral edge gap for C0; full = centred, half = half overlap
P_E_PSI = ("full", 0.0, 0.25, 0.5, 1.0)                # where the psi grids are solved (0.0 and 0.5 added in v2)
# both-direction checks for the parallel k: (toward (gap A, gap B), away (gap A, gap B)).  "small" is kept as it was
# in v1 (its away side is all minimum when side by side, so it tests nothing there).
P_KCHK = {"open": (("open", "open"), ("open", "open")), "mixed": (("3s", "7s"), ("7s", "open")),
          "c33": (("3s", "3s"), ("3s", "3s")), "c7s": (("7s", "s"), ("s", "7s")), "cso": (("s", "open"), ("open", "s")),
          "co3": (("open", "3s"), ("3s", "open")), "c27": (("2.5um", "7s"), ("7s", "2.5um")),
          "c3oo": (("3s", "open"), ("open", "open"))}
X_WIDE = (2, 4)                                        # crossing: phi of a wide wire's own side, at these widths
X_WIDE_GAPS = ("3s", "7s", "2.5um", "open")



C0_FLOOR = 1e-6   # fF(/um): written for a C0 that solved <= 0 (pex takes log(C0), so it must be > 0); Dec 28

def dir_sides(e, tg, ag):
    """sides dict for a parallel case from the toward / away states.  Side by side, B sits at +y: toward = (A+, B-),
    away = (A-, B+).  Centred (full overlap): + = (A+, B+), - = (A-, B-)."""
    if e == "full":
        return {"A+": tg[0], "B+": tg[1], "A-": ag[0], "B-": ag[1]}
    return {"A+": tg[0], "B-": tg[1], "A-": ag[0], "B+": ag[1]}
P_WIDTHS = ((1, 1), (3, 1), (1, 3), (3, 3))
P_L = (1.5, 3.0)
PEX_VERSION = 1                                        # part of every case: do not change (keeps results)


def gap_um(lay, g):
    """gap label -> um (None for open)"""
    if g == "open":
        return None
    for lab in X_GAPS + P_GAPS:
        if lab[0] == g:
            return lab[1] * LAYERS[lay]["s"] if lab[1] else lab[2]
    raise KeyError(g)


def side(lay, g, depth=DEPTH_REF):
    if g == "open":
        return []
    w, s = LAYERS[lay]["w"], LAYERS[lay]["s"]
    return [(gap_um(lay, g), w)] + [(s, w)] * (depth - 1)


def centre_d(e, wA, wB):
    if e == "full":
        return 0.0
    if e == "half":
        return round(min(wA, wB) / 2, 6)              # B's centre shifted by half the narrower width
    return round(e + (wA + wB) / 2, 6)


def mk(kind, lo, hi, sides, wA=None, wB=None, e="full", Ls=None):
    wA = wA or LAYERS[lo]["w"]; wB = wB or LAYERS[hi]["w"]
    sd = {k: side(lo if k[0] == "A" else hi, "s") for k in ("A+", "A-", "B+", "B-")}
    for k, v in sides.items():
        g, dep = (v, DEPTH_REF) if isinstance(v, str) else v
        sd[k] = side(lo if k[0] == "A" else hi, g, dep)
    c = dict(kind=kind, lo=lo, hi=hi, wA=wA, wB=wB,
             nbs={"A": IS.nb_set(wA / 2, sd["A+"], sd["A-"]), "B": IS.nb_set(wB / 2, sd["B+"], sd["B-"])},
             Ls=list(Ls or ((X_L,) if kind == "cross" else P_L)), gen=PEX_VERSION)
    if kind == "par":
        c["d"] = centre_d(e, wA, wB); c["e"] = e
    return c


def make_cases():
    C = {}
    for lo, hi in PAIRS:
        wl, wh = LAYERS[lo]["w"], LAYERS[hi]["w"]
        t = f"X/{lo}-{hi}"
        # C0: widths
        for ma in X_WIDTHS:
            for mb in X_WIDTHS:
                C[f"{t}/C0/A{ma}x-B{mb}x"] = mk("cross", lo, hi, {}, ma * wl, mb * wh, Ls=(X_L, X_L_CHECK))
        # phi per side (A's layer: side A+, B's layer: side B+), at minimum widths
        for sd in ("A+", "B+"):
            for g, deps in X_DEPTHS.items():
                for dep in deps:
                    if g == "s" and dep == DEPTH_REF:
                        continue
                    C[f"{t}/phi/{sd}/{g}/d{dep}"] = mk("cross", lo, hi, {sd: (g, dep)})
            C[f"{t}/phi/{sd}/open"] = mk("cross", lo, hi, {sd: "open"})
        # width check: does phi measured at minimum widths hold for a 4x-wide A?
        for sd, g in (("A+", "3s"), ("A+", "open"), ("B+", "3s"), ("B+", "open")):
            C[f"{t}/wchk/{sd}/{g}"] = mk("cross", lo, hi, {sd: g}, 4 * wl, wh)
        C[f"{t}/wchk/base"] = mk("cross", lo, hi, {}, 4 * wl, wh)
        # phi of a wide wire's own side (the other wire at minimum width; its phi does not depend on this width)
        for sd in ("A+", "B+"):
            for m in X_WIDE:
                for g in X_WIDE_GAPS:
                    wa, wb = (m * wl, wh) if sd[0] == "A" else (wl, m * wh)
                    C[f"{t}/phiw/{sd}/w{m}/{g}"] = mk("cross", lo, hi, {sd: g}, wa, wb)
        # k: two sides of the same wire
        for name, sides in (("A-open-open", {"A+": "open", "A-": "open"}), ("A-3s-7s", {"A+": "3s", "A-": "7s"}),
                            ("A-open-lone", {"A+": "open", "A-": ("s", 1)}), ("B-open-open", {"B+": "open", "B-": "open"})):
            C[f"{t}/k/{name}"] = mk("cross", lo, hi, sides)
        # ---- parallel
        t = f"P/{lo}-{hi}"
        for ma, mb in P_WIDTHS:
            for e in P_E_C0:
                C[f"{t}/C0/A{ma}x-B{mb}x/e{e}"] = mk("par", lo, hi, {}, ma * wl, mb * wh, e)
        gl = [g[0] for g in P_GAPS] + ["open"]
        for e in P_E_PSI:
            dirs = ("toward",) if e == "full" else ("toward", "away")
            for dr in dirs:
                sa, sb = ("A+", "B-") if dr == "toward" else ("A-", "B+")      # B sits at +y: A+ and B- face each other
                if e == "full":
                    sa, sb = "A+", "B+"                                       # centred: + direction of both
                for ga in gl:
                    for gb in gl:
                        if ga == gb == "s":
                            continue
                        C[f"{t}/psi/e{e}/{dr}/A{ga}-B{gb}"] = mk("par", lo, hi, {sa: ga, sb: gb}, e=e)
            for name, (tg, ag) in P_KCHK.items():
                C[f"{t}/k/e{e}/{name}"] = mk("par", lo, hi, dir_sides(e, tg, ag), e=e)
            C[f"{t}/k/e{e}/small"] = mk("par", lo, hi, {"A+": "2.5um", "A-": "s", "B+": "s", "B-": "3s"}, e=e)
    return C


CASES = make_cases()


def lengths(c):
    return tuple(c["Ls"])


def settings(a):
    return types.SimpleNamespace(mesh=a.mesh, diel_mesh=a.diel_mesh, margin=1.0, depth=None, tol=1e-3, uniform=None)


def key(cid, L, a):
    st = settings(a)
    blob = json.dumps([CASES[cid], L, st.mesh, st.diel_mesh, MEDIA, LAYERS, SUB_Z, IS.MARGIN], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def run_one(task):
    cid, L, a = task
    import Fc_Cap3d as F
    st = settings(a)
    win, conds = IS.build(CASES[cid], L, st.mesh)
    t0 = time.time()
    p, _, _ = F.build_geometry(win, MEDIA, conds, st, cid)
    C = np.array(p.solve()) * 1e9
    n = [x.split("%")[0] for x in p.conductors()]
    return dict(case=cid, L=L, key=key(cid, L, a), AB=float(-C[n.index("A"), n.index("B")]), sec=time.time() - t0)


def load(path):
    out = {}
    if os.path.exists(path):
        for l in open(path):
            if l.strip():
                r = json.loads(l); out[r["key"]] = r
    return out


def value(cid, res, a):
    c = CASES[cid]
    if c["kind"] == "cross":
        r = res.get(key(cid, X_L, a))
        return r["AB"] if r else None
    rs = [res.get(key(cid, L, a)) for L in P_L]
    return (rs[1]["AB"] - rs[0]["AB"]) / (P_L[1] - P_L[0]) if all(rs) else None


def combine(f1, f2, k):
    a, b = f1 - 1, f2 - 1
    return 1 + a + b + k * a * b


def fit_k(rows):
    """rows: (f1, f2, true F); k minimising the squared RELATIVE errors (so large-F checks do not dominate)"""
    num = sum((t - 1 - (f1 - 1) - (f2 - 1)) * (f1 - 1) * (f2 - 1) / t ** 2 for f1, f2, t in rows)
    den = sum(((f1 - 1) * (f2 - 1) / t) ** 2 for f1, f2, t in rows)
    return num / den if den > 0 else 0.0


# ------------------------------------------------------------------------------------------------ tables
def tables(res, a):
    """everything needed for the file and the summary; missing values -> None"""
    v = {cid: value(cid, res, a) for cid in CASES}
    T = {}
    for lo, hi in PAIRS:
        wl, wh = LAYERS[lo]["w"], LAYERS[hi]["w"]
        t = f"X/{lo}-{hi}"
        x = dict(C0={}, phi={"A": {}, "B": {}}, k=None, kfit=[], wchk=[], conv=[])
        base = v.get(f"{t}/C0/A1x-B1x")
        for ma in X_WIDTHS:
            for mb in X_WIDTHS:
                cid = f"{t}/C0/A{ma}x-B{mb}x"
                x["C0"][(ma * wl, mb * wh)] = v.get(cid)
                r8, r10 = res.get(key(cid, X_L, a)), res.get(key(cid, X_L_CHECK, a))
                if r8 and r10:
                    x["conv"].append((cid, r10["AB"] / r8["AB"] - 1))
        if base:
            for sd, lay in (("A+", "A"), ("B+", "B")):
                ly = lo if lay == "A" else hi
                x["phi"][lay][(gap_um(ly, "s"), DEPTH_REF)] = 1.0
                for g, deps in X_DEPTHS.items():
                    for dep in deps:
                        if g == "s" and dep == DEPTH_REF:
                            continue
                        val = v.get(f"{t}/phi/{sd}/{g}/d{dep}")
                        if val is not None:
                            x["phi"][lay][(gap_um(ly, g), dep)] = val / base
                o = v.get(f"{t}/phi/{sd}/open")
                if o is not None:
                    x["phi"][lay][(None, 0)] = o / base
            pa, pb = x["phi"]["A"], x["phi"]["B"]
            rows = []
            for name, f1, f2, lay in (("A-open-open", pa.get((None, 0)), pa.get((None, 0)), "A"),
                                      ("A-3s-7s", pa.get((gap_um(lo, "3s"), 3)), pa.get((gap_um(lo, "7s"), 3)), "A"),
                                      ("A-open-lone", pa.get((None, 0)), pa.get((gap_um(lo, "s"), 1)), "A"),
                                      ("B-open-open", pb.get((None, 0)), pb.get((None, 0)), "B")):
                tv = v.get(f"{t}/k/{name}")
                if tv is not None and f1 and f2:
                    rows.append((f1, f2, tv / base)); x["kfit"].append((name, f1, f2, tv / base))
            if rows:
                x["k"] = fit_k(rows)
            wb = v.get(f"{t}/wchk/base")
            if wb:
                for sd, g in (("A+", "3s"), ("A+", "open"), ("B+", "3s"), ("B+", "open")):
                    wv = v.get(f"{t}/wchk/{sd}/{g}")
                    lay, ly = ("A", lo) if sd[0] == "A" else ("B", hi)
                    ref = x["phi"][lay].get((None, 0) if g == "open" else (gap_um(ly, g), 3))
                    if wv is not None and ref:
                        x["wchk"].append((f"{sd} {g}", wv / wb, ref))
            x["phiw"] = {"A": {}, "B": {}}
            for sd, lay in (("A+", "A"), ("B+", "B")):
                ly = lo if lay == "A" else hi
                for m in X_WIDE:
                    bw = v.get(f"{t}/C0/A{m}x-B1x" if lay == "A" else f"{t}/C0/A1x-B{m}x")
                    for g in X_WIDE_GAPS:
                        val = v.get(f"{t}/phiw/{sd}/w{m}/{g}")
                        if bw and val is not None:
                            w = m * LAYERS[ly]["w"]
                            x["phiw"][lay][(w, gap_um(ly, g))] = val / bw
        T[t] = x
        # ---- parallel
        t = f"P/{lo}-{hi}"
        p = dict(C0={}, psi={}, k={}, kfit=[])
        for ma, mb in P_WIDTHS:
            for e in P_E_C0:
                wa, wbb = ma * wl, mb * wh
                ee = edge_gap(e, wa, wbb)
                p["C0"][(wa, wbb, ee)] = v.get(f"{t}/C0/A{ma}x-B{mb}x/e{e}")
        gl = [g[0] for g in P_GAPS] + ["open"]
        for e in P_E_PSI:
            b0 = v.get(f"{t}/C0/A1x-B1x/e{e}")
            if not b0:
                continue
            ee = edge_gap(e, wl, wh)
            for dr in (("toward",) if e == "full" else ("toward", "away")):
                grid = {}
                for ga in gl:
                    for gb in gl:
                        val = 1.0 * b0 if ga == gb == "s" else v.get(f"{t}/psi/e{e}/{dr}/A{ga}-B{gb}")
                        if val is not None:
                            grid[(gap_um(lo, ga), gap_um(hi, gb))] = val / b0
                p["psi"][(ee, dr)] = grid
                if e == "full":
                    p["psi"][(ee, "away")] = grid
            tw, aw = p["psi"].get((ee, "toward"), {}), p["psi"].get((ee, "away"), {})
            g = lambda grid, ga, gb: grid.get((gap_um(lo, ga), gap_um(hi, gb)))
            rows = []
            for name, (tg, ag) in P_KCHK.items():
                tv = v.get(f"{t}/k/e{e}/{name}")
                f1, f2 = g(tw, *tg), g(aw, *ag)
                if tv is not None and f1 and f2:
                    rows.append((f1, f2, tv / b0)); p["kfit"].append((e, name, f1, f2, tv / b0))
            if rows:
                p["k"][ee] = fit_k(rows)
        T[t] = p
    return T


def edge_gap(e, wA, wB):
    return round(centre_d(e, wA, wB) - (wA + wB) / 2, 6) + 0.0      # + 0.0: no "-0" in the file


def fmt_g(g):
    return "OPEN" if g is None else f"{g:g}"


def write(path, a):
    res = load(a.out)
    T = tables(res, a)
    L = [f"# SAMPEX inter-layer coupling table, {G.STACK.NAME} stack (FastCap2, Interlayer_Gen.py v{PEX_VERSION})",
         "# combine(f1, f2; k) = 1 + (f1-1) + (f2-1) + k (f1-1)(f2-1)",
         "# XTABLE <lower> <upper>: crossing, fF per crossing.  C = C0(wA,wB) x combine(phiA+, phiA-; K) x combine(phiB+, phiB-; K)",
         "#   C0 <wA> <wB> <fF>                 all four sides at minimum spacing, depth " + str(DEPTH_REF),
         "#   PHI A|B <gap um|OPEN> <depth> <phi>   one side of the lower (A) / upper (B) wire, minimum width",
         "#   PHIW A|B <width> <gap um|OPEN> <phi>  one side of a WIDER wire (depth 3); for other depths use",
         "#        phi(g, depth, w) = PHIW(w, g) x PHI(g, depth) / PHI(g, 3); interpolate in log(width)",
         "# PTABLE <lower> <upper>: parallel run, fF per um.  C = C0(e,wA,wB) x combine(psiT, psiA; K(e))",
         "#   K <e> <k>                         combining constant at lateral edge gap e (interpolate in e)",
         "#   C0 <wA> <wB> <e> <fF/um>          e = lateral edge gap (negative = overlap)",
         "#   PSI <e> TOWARD|AWAY <gap on A's layer|OPEN> <gap on B's layer|OPEN> <psi>", ""]
    missing = 0
    for lo, hi in PAIRS:
        x = T[f"X/{lo}-{hi}"]
        L.append(f"XTABLE {lo} {hi}")
        L.append(f"  K {x['k']:.4f}" if x["k"] is not None else "  # K missing"); missing += x["k"] is None
        for (wa, wb), c in sorted(x["C0"].items()):
            if c is None:
                missing += 1; L.append(f"  # C0 {wa:g} {wb:g} missing"); continue
            if c <= 0:                       # below the solver's noise; pex interpolates C0 in log, so not 0
                print(f"  note: C0 {lo}-{hi} {wa:g} {wb:g} solved {c:.3g}, written as {C0_FLOOR:g}")
                L.append(f"  C0 {wa:g} {wb:g} {C0_FLOOR:g}    # solved {c:.6g}"); continue
            L.append(f"  C0 {wa:g} {wb:g} {c:.6g}")
        for lay in ("A", "B"):
            for (g, dep), f in sorted(x["phi"][lay].items(), key=lambda kv: (kv[0][0] is None, kv[0][0] or 0, kv[0][1])):
                L.append(f"  PHI {lay} {fmt_g(g)} {dep} {f:.5f}")
        for lay in ("A", "B"):
            for (w, g), f in sorted(x.get("phiw", {}).get(lay, {}).items(), key=lambda kv: (kv[0][0], kv[0][1] is None, kv[0][1] or 0)):
                L.append(f"  PHIW {lay} {w:g} {fmt_g(g)} {f:.5f}")
        L.append("END"); L.append("")
        p = T[f"P/{lo}-{hi}"]
        L.append(f"PTABLE {lo} {hi}")
        for e in sorted(p["k"]):
            L.append(f"  K {e:g} {p['k'][e]:.4f}")
        if not p["k"]:
            L.append("  # K missing"); missing += 1
        for (wa, wb, e), c in sorted(p["C0"].items()):
            if c is None:
                missing += 1; L.append(f"  # C0 {wa:g} {wb:g} {e:g} missing"); continue
            if c <= 0:                       # far past the edge: coupling below the solver's noise
                print(f"  note: C0 {lo}-{hi} {wa:g} {wb:g} e {e:g} solved {c:.3g}, written as {C0_FLOOR:g}")
                L.append(f"  C0 {wa:g} {wb:g} {e:g} {C0_FLOOR:g}    # solved {c:.6g}"); continue
            L.append(f"  C0 {wa:g} {wb:g} {e:g} {c:.6g}")
        for (e, dr), grid in sorted(p["psi"].items()):
            for (ga, gb), f in sorted(grid.items(), key=lambda kv: (kv[0][0] is None, kv[0][0] or 0, kv[0][1] is None, kv[0][1] or 0)):
                L.append(f"  PSI {e:g} {dr.upper()} {fmt_g(ga)} {fmt_g(gb)} {f:.5f}")
        L.append("END"); L.append("")
    open(path, "w").write("\n".join(L))
    print(f"wrote {path}" + (f"  ({missing} entries missing -- not everything is solved yet)" if missing else ""))


def summary(a):
    res = load(a.out)
    T = tables(res, a)
    n_done = sum(1 for cid in CASES for L in lengths(CASES[cid]) if key(cid, L, a) in res)
    n_all = sum(len(lengths(c)) for c in CASES.values())
    print(f"{n_done} / {n_all} solves done\n")
    for lo, hi in PAIRS:
        x = T[f"X/{lo}-{hi}"]
        print(f"== crossing {lo} x {hi}")
        c0 = x["C0"]
        if any(c0.values()):
            print("   C0 (fF), rows wA, columns wB: " + "  ".join(f"{m}x" for m in X_WIDTHS))
            for ma in X_WIDTHS:
                wa = ma * LAYERS[lo]["w"]
                print(f"     {wa:6.3g}  " + "".join(f"{c0[(wa, mb * LAYERS[hi]['w'])]:9.5f}" if c0[(wa, mb * LAYERS[hi]['w'])]
                                                 else f"{'-':>9}" for mb in X_WIDTHS))
        if x["conv"]:
            g = [abs(c) for _, c in x["conv"]]
            print(f"   C0 change 8 -> 10 um: max {100 * max(g):.1f}%  (small = settled)")
        for lay in ("A", "B"):
            ph = x["phi"][lay]
            if len(ph) > 1:
                ly = lo if lay == "A" else hi
                print(f"   phi, {lay} side ({ly}): rows gap, columns depth " + " ".join(str(d) for d in (1, 2, 3, 6, 9)))
                for g, deps in X_DEPTHS.items():
                    gu = gap_um(ly, g)
                    print(f"     {g:<6}" + "".join(f"{ph[(gu, d)]:7.2f}" if (gu, d) in ph else f"{'':>7}" for d in (1, 2, 3, 6, 9)))
                if (None, 0) in ph:
                    print(f"     {'open':<6}{ph[(None, 0)]:7.2f}")
        if x["wchk"]:
            print("   width check (A 4x wide): phi measured there vs the min-width phi: " +
                  "   ".join(f"{n} {w:.2f} vs {r:.2f} ({100 * (w / r - 1):+.0f}%)" for n, w, r in x["wchk"]))
        if x.get("phiw") and any(x["phiw"].values()):
            for lay in ("A", "B"):
                ly = lo if lay == "A" else hi
                rows_ = sorted(x["phiw"][lay].items(), key=lambda kv: (kv[0][0], kv[0][1] is None, kv[0][1] or 0))
                if rows_:
                    print(f"   phi of a wide {lay} wire ({ly}), depth 3, vs min width: " + "   ".join(
                        f"w{w:g} {fmt_g(g)} {f:.2f}" + (f" ({x['phi'][lay][(g if g is not None else None, 3 if g is not None else 0)]:.2f})"
                                                       if (g, 3 if g is not None else 0) in x['phi'][lay] else "")
                        for (w, g), f in rows_))
        if x["k"] is not None:
            print(f"   k = {x['k']:.3f};  checks: " + "   ".join(
                f"{n} {100 * (combine(f1, f2, x['k']) / t - 1):+.1f}%" for n, f1, f2, t in x["kfit"]))
        p = T[f"P/{lo}-{hi}"]
        print(f"== parallel {lo} x {hi}")
        c0 = p["C0"]
        if any(c0.values()):
            print("   C0 (fF/um) by lateral edge gap e (negative = overlap):")
            for (ma, mb) in P_WIDTHS:
                wa, wb = ma * LAYERS[lo]["w"], mb * LAYERS[hi]["w"]
                ks = sorted(k for k in c0 if k[0] == wa and k[1] == wb)
                print(f"     wA {wa:<5g} wB {wb:<5g}  " + "  ".join(f"e{k[2]:+.3g}: {c0[k]:.5f}" if c0[k] else f"e{k[2]:+.3g}: -" for k in ks))
        for (e, dr), grid in sorted(p["psi"].items()):
            if e == edge_gap("full", LAYERS[lo]["w"], LAYERS[hi]["w"]) and dr == "away":
                continue
            if len(grid) > 1:
                op = grid.get((None, None))
                print(f"   psi e {e:+.3g} {dr}: {len(grid)} entries" + (f", both layers open {op:.2f}" if op else ""))
        for e in P_E_PSI:
            ee = edge_gap(e, LAYERS[lo]["w"], LAYERS[hi]["w"])
            ch = [r for r in p["kfit"] if r[0] == e]
            if ee in p["k"] and ch:
                k = p["k"][ee]
                print(f"   k at e {e}: {k:.3f};  checks: " + "  ".join(
                    f"{n} {100 * (combine(f1, f2, k) / t - 1):+.0f}%" for _, n, f1, f2, t in ch))
        print()
    t = sum(r["sec"] for r in res.values())
    print(f"{len(res)} solves, {t / 60:.1f} core-minutes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--kind", choices=("cross", "par"), default=None)
    ap.add_argument("--pairs", default=None, help="comma list, e.g. li1-met1,met1-met2")
    ap.add_argument("--mesh", type=float, default=0.08)
    ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--out", default=G.Stack.result_path("Interlayer_Gen.jsonl", HERE))
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--write", default=None, metavar="FILE")
    a = ap.parse_args()
    if a.summary:
        summary(a); sys.exit()
    if a.write:
        write(a.write, a); sys.exit()
    pairs = set(a.pairs.split(",")) if a.pairs else {f"{lo}-{hi}" for lo, hi in PAIRS}
    want = [k for k, c in CASES.items() if f"{c['lo']}-{c['hi']}" in pairs and (not a.kind or c["kind"] == a.kind)]
    if a.list:
        for kind in ("cross", "par"):
            ks = [k for k in want if CASES[k]["kind"] == kind]
            print(f"{kind}: {len(ks)} cases, {sum(len(lengths(CASES[k])) for k in ks)} solves")
        sys.exit()
    done = load(a.out)
    tasks = [(k, L, a) for k in want for L in lengths(CASES[k]) if key(k, L, a) not in done]
    tasks = G.Stack.pending(tasks, lambda t: t[0])
    # heaviest first: crossings, wide pitch layers, long wires, deep arrays
    def cost(t):
        c = CASES[t[0]]
        n = len(c["nbs"]["A"]) + len(c["nbs"]["B"])
        return (c["kind"] == "cross", LAYERS[c["lo"]]["s"], t[1], n)
    tasks.sort(key=cost, reverse=True)
    print(f"{len(want)} cases, {len(tasks)} solves to run, {a.jobs} at a time -> {a.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        for n, f in enumerate(cf.as_completed([ex.submit(run_one, t) for t in tasks]), 1):
            r = f.result()
            with open(a.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  [{n}/{len(tasks)}] {r['case']:<40} L={r['L']:.2f}  C_AB={r['AB']:.5f}  {r['sec']:.0f} s  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    summary(a)