#!/usr/bin/env python3
"""Inter-layer coupling study on the CapBench (Sky130HD) stack: which inputs matter, before an inter-layer table.

    python3 Interlayer_Study.py --list
    python3 Interlayer_Study.py --jobs 12                 # everything not solved yet
    python3 Interlayer_Study.py --group X --jobs 12       # one group
    python3 Interlayer_Study.py --summary

Same solver setup as Captable_Gen.py (Fc_Cap3d.build_geometry: CapBench's 13 dielectric layers, substrate plate,
graded planes).  All capacitances are C(A,B) (off-diagonal) in fF.  Groups:
  X   ORTHOGONAL crossing on ADJACENT layers: A on the lower layer running east-west (x), B on the upper layer
      running north-south (y), crossing once in the middle.  C = the capacitance of that one crossing.
      A crossing has no fixed value on its own: with nothing around, C keeps growing with wire length (fringe
      reaching far along both wires; met1 x met2: 0.06 / 0.11 / 0.14 / 0.17 fF at 2 / 4 / 6 / 8 um).  So each
      crossing sits in an ARRAY: NB parallel neighbours on each side of A (A's layer) and of B (B's layer), at
      pitch = minimum pitch ("min") or twice it ("2x"); "none" = isolated, kept only as a reference.
      Solved at two lengths (4 and 6 um); the summary shows how much C still grows from 4 to 6.
      layer pairs li1/met1, met1/met2, met2/met3, met3/met4; widths min x min, A 4x wide, B 4x wide
  Y   orthogonal crossing TWO layers apart (li1 x met2, met1 x met3), in min-pitch arrays, with the layer between
      empty / a solid plane / 50% stripes parallel to A / 50% stripes parallel to B
  P   parallel wires on adjacent layers (both along x), B shifted sideways: centre offset d from 0 (fully
      overlapping) to well past the edge (no overlap, fringe only).  Per-um from two lengths.
      met1/met2 and li1/met1 at minimum widths; met1/met2 with B 4x wide
  N   neighbours for the PARALLEL case: P at min width with same-layer neighbours of A (min spacing, both sides)
      and/or of B -- does a neighbour take coupling away, as planes did for sidewall coupling?  (Crossings get
      their neighbours from the arrays in X.)
  D   DENSITY CHECK (added after X/Y/P/N; those cases are unchanged).  Can one number per layer -- the metal
      fraction (union area) in a band of width R on each side of the wire, on the wire's own layer -- stand in for
      the neighbours?  met1 x met2 at minimum width, crossing (C per crossing) and parallel at d = 0 (per um).
        regular: 3 neighbours each side, pitch 1x / 2x / 4x min pitch on A's layer x the same on B's layer
                 (9 per shape) -> the table a density axis would hold
        irregular: one-sided, single neighbours, uneven gaps, 1.5x pitch, wide neighbours, mixed
      Each irregular case is predicted from the regular ones by interpolating in (density A, density B), for band
      widths R = 0.5 / 1 / 2 um, and also by interpolating in nearest-neighbour gap instead.  The summary gives the
      prediction error of each, which decides the measure (and R) for the inter-layer table.
  S   PER-SIDE FACTORS (added after D; earlier cases unchanged).  A crossing / parallel run has four sides (two per
      wire).  Three are held at a minimum-pitch array, ONE is varied: the nearest gap g1 (min spacing s, 3s = 2x
      pitch, 7s = 4x pitch, 1.5 um, 2.5 um, or nothing at all = "open") and what is behind that first neighbour
      (the array continues, a 3s gap, a 1 um gap, or nothing = "lone").  phi = C / C(all four sides at min).
      A few cases vary two sides at once, to check that the per-side factors multiply.
      Crossings: met1 x met2, lengths 6 and 8 um.  Parallel: li1 x met1 at d = 0 and side by side (edge gap 0.25 um),
      met1 x met2 at d = 0.
  Q   PARALLEL, PER DIRECTION (added after S; earlier cases unchanged).  In a parallel run A's + side and B's + side
      face the same way, so they are one "direction".  For one direction, a grid of (gap on A's layer) x (gap on
      B's layer), each s / 3s / 7s / 2.5 um / open; the other direction at min pitch.  psi = C / C(all min).
      A few cases vary both directions, to check C = C0 x [1 + (psi+ - 1) + (psi- - 1)].
      li1 x met1 at d = 0 (+ only: symmetric) and side by side (edge gap 0.25 um: + = toward B, - = away),
      met1 x met2 at d = 0.
  Z   C0 SETTLING: the all-min crossing (met1 x met2) with 3 and with 6 array neighbours per side, at 6 / 8 / 10 um,
      and the same with one side open (does phi depend on the array size?)
Every case is also compared with what pex computes today: eps 3.9 x overlap area / vertical gap (adjacent layers
only; nothing for Y, nothing for P once the wires stop overlapping).
Results: Interlayer_Study.jsonl.
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, os, sys, time, types
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Captable_Gen as G

LAYERS, ORDER, MEDIA, SUB_Z = G.LAYERS, G.ORDER, G.MEDIA, G.SUB_Z
EPS0 = 8.854187817e-3          # fF/um
CROSS_L = (4.0, 6.0)           # crossing wire lengths (convergence check)
NB = 3                         # array neighbours on each side, per layer
MARGIN = 2.0


def gap(lo, hi):
    return LAYERS[hi]["z"] - (LAYERS[lo]["z"] + LAYERS[lo]["t"])


KS = (1, 2, 4)                 # group D: regular-array pitches, in multiples of the minimum pitch
RS = (0.5, 1.0, 2.0)           # group D: density band widths tried (um)


def nb_side(hw, seq):
    """neighbours outward from a wire of half-width hw: seq = [(edge gap, width), ...] -> [[centre, width], ...]"""
    out, edge = [], hw
    for g, w in seq:
        out.append([round(edge + g + w / 2, 6), w]); edge += g + w
    return out


def nb_set(hw, plus, minus):
    return nb_side(hw, plus) + [[-c, w] for c, w in nb_side(hw, minus)]


def d_cases():
    C = {}
    lo, hi = "met1", "met2"
    wl, sl, wh, sh = LAYERS[lo]["w"], LAYERS[lo]["s"], LAYERS[hi]["w"], LAYERS[hi]["s"]

    def reg(w, s, k, n=NB):                  # n neighbours at pitch k x min pitch (edge gap k*(w+s) - w)
        return [(k * (w + s) - w, w)] * n

    def mk(name, A, B, shapes=("cross", "par")):
        for kind in shapes:
            c = dict(group="D", kind=kind, lo=lo, hi=hi, wA=wl, wB=wh, nbs={"A": A, "B": B})
            if kind == "par":
                c["d"] = 0.0
            C[f"D/{kind}/{name}"] = c
    for kA in KS:
        for kB in KS:
            ra, rb = reg(wl, sl, kA), reg(wh, sh, kB)
            mk(f"reg/A{kA}-B{kB}", nb_set(wl / 2, ra, ra), nb_set(wh / 2, rb, rb))
    mA, mB = reg(wl, sl, 1), reg(wh, sh, 1)
    A2, B2, B4 = reg(wl, sl, 2), reg(wh, sh, 2), reg(wh, sh, 4)
    A4 = reg(wl, sl, 4)
    irr = {
        "A-one-sided":        (nb_set(wl / 2, mA, []), nb_set(wh / 2, mB, mB), True),
        "B-one-sided":        (nb_set(wl / 2, mA, mA), nb_set(wh / 2, mB, []), False),
        "both-one-sided":     (nb_set(wl / 2, mA, []), nb_set(wh / 2, mB, []), True),
        "A-single":           (nb_set(wl / 2, mA[:1], mA[:1]), nb_set(wh / 2, mB, mB), True),
        "both-single":        (nb_set(wl / 2, mA[:1], mA[:1]), nb_set(wh / 2, mB[:1], mB[:1]), False),
        "A-uneven":           (nb_set(wl / 2, [(sl, wl), (3 * sl, wl), (sl, wl)], [(sl, wl), (3 * sl, wl), (sl, wl)]),
                               nb_set(wh / 2, mB, mB), False),
        "pitch1.5":           (nb_set(wl / 2, reg(wl, sl, 1.5), reg(wl, sl, 1.5)),
                               nb_set(wh / 2, reg(wh, sh, 1.5), reg(wh, sh, 1.5)), True),
        "A-min-vs-2x":        (nb_set(wl / 2, A2, mA), nb_set(wh / 2, mB, mB), True),
        "A-wide-nb":          (nb_set(wl / 2, [(sl, 4 * wl), (sl, 4 * wl)], [(sl, 4 * wl), (sl, 4 * wl)]),
                               nb_set(wh / 2, mB, mB), False),
        "A-min-vs-4x/B2x":    (nb_set(wl / 2, A4, mA), nb_set(wh / 2, B2, B2), False),
        "B-2x-vs-4x":         (nb_set(wl / 2, mA, mA), nb_set(wh / 2, B2, B4), False),
        "wide-nb-at-2s/B2x":  (nb_set(wl / 2, [(2 * sl, 4 * wl)], [(2 * sl, 4 * wl)]), nb_set(wh / 2, B2, B2), False),
    }
    for name, (A, B, par) in irr.items():
        mk(f"irr/{name}", A, B, ("cross", "par") if par else ("cross",))
    return C


S_G1 = (("s", 1), ("3s", 3), ("7s", 7), ("1.5um", None, 1.5), ("2.5um", None, 2.5))
S_BEHIND = ("arr", "3s", "1um", "lone")


def s_cases():
    C = {}

    def seq(lay, g1, behind):
        w, s = LAYERS[lay]["w"], LAYERS[lay]["s"]
        if g1 == "open":
            return []
        lab = dict((x[0], x) for x in S_G1)[g1]
        g = lab[1] * s if lab[1] else lab[2]
        tail = {"arr": [(s, w), (s, w)], "3s": [(3 * s, w), (s, w)], "1um": [(1.0, w), (s, w)], "lone": []}[behind]
        return [(g, w)] + tail

    def mk(kind, lo, hi, d, name, sides):
        wA, wB = LAYERS[lo]["w"], LAYERS[hi]["w"]
        sd = {k: seq(lo if k[0] == "A" else hi, "s", "arr") for k in ("A+", "A-", "B+", "B-")}
        for k, (g1, beh) in sides.items():
            sd[k] = seq(lo if k[0] == "A" else hi, g1, beh)
        c = dict(group="S", kind=kind, lo=lo, hi=hi, wA=wA, wB=wB,
                 nbs={"A": nb_set(wA / 2, sd["A+"], sd["A-"]), "B": nb_set(wB / 2, sd["B+"], sd["B-"])})
        if kind == "cross":
            c["Ls"] = [6.0, 8.0]
        else:
            c["d"] = d
        tag = f"{kind}/{lo}-{hi}" + (f"/d{d:g}" if kind == "par" else "")
        C[f"S/{tag}/{name}"] = c

    def one_side(kind, lo, hi, d, side, full):
        if full:
            for g in S_G1:
                for b in S_BEHIND:
                    if not (side == "A+" and g[0] == "s" and b == "arr"):
                        mk(kind, lo, hi, d, f"{side}/{g[0]}-{b}", {side: (g[0], b)})
        else:
            for g1, b in (("3s", "arr"), ("7s", "arr"), ("2.5um", "arr"), ("s", "lone")):
                mk(kind, lo, hi, d, f"{side}/{g1}-{b}", {side: (g1, b)})
        mk(kind, lo, hi, d, f"{side}/open", {side: ("open", "")})

    # crossings, met1 x met2
    mk("cross", "met1", "met2", 0, "base", {})
    one_side("cross", "met1", "met2", 0, "A+", True)
    one_side("cross", "met1", "met2", 0, "B+", False)
    for name, sides in (("A+open,A-open", {"A+": ("open", ""), "A-": ("open", "")}),
                        ("A+open,B+open", {"A+": ("open", ""), "B+": ("open", "")}),
                        ("A+lone,B+lone", {"A+": ("s", "lone"), "B+": ("s", "lone")}),
                        ("A+3s,A-7s", {"A+": ("3s", "arr"), "A-": ("7s", "arr")}),
                        ("A+open,A-lone", {"A+": ("open", ""), "A-": ("s", "lone")})):
        mk("cross", "met1", "met2", 0, f"2side/{name}", sides)
    # parallel runs
    def par_set(lo, hi, d, sides_full, sides_small):
        mk("par", lo, hi, d, "base", {})
        for sd in sides_full:
            for g1 in ("s", "3s", "7s", "2.5um"):
                for b in ("arr", "lone"):
                    if not (g1 == "s" and b == "arr"):
                        mk("par", lo, hi, d, f"{sd}/{g1}-{b}", {sd: (g1, b)})
            mk("par", lo, hi, d, f"{sd}/open", {sd: ("open", "")})
        for sd in sides_small:
            for g1, b in (("7s", "arr"), ("s", "lone")):
                mk("par", lo, hi, d, f"{sd}/{g1}-{b}", {sd: (g1, b)})
            mk("par", lo, hi, d, f"{sd}/open", {sd: ("open", "")})
    edge = (LAYERS["li1"]["w"] + LAYERS["met1"]["w"]) / 2 + 0.25
    par_set("li1", "met1", 0.0, ["A+"], ["B+"])
    mk("par", "li1", "met1", 0.0, "2side/A+open,A-open", {"A+": ("open", ""), "A-": ("open", "")})
    mk("par", "li1", "met1", 0.0, "2side/A+open,B+open", {"A+": ("open", ""), "B+": ("open", "")})
    par_set("li1", "met1", round(edge, 6), ["A+"], ["A-", "B+", "B-"])
    par_set("met1", "met2", 0.0, ["A+"], ["B+"])
    mk("par", "met1", "met2", 0.0, "2side/A+open,A-open", {"A+": ("open", ""), "A-": ("open", "")})
    mk("par", "met1", "met2", 0.0, "2side/A+open,B+open", {"A+": ("open", ""), "B+": ("open", "")})
    return C


def side_seq(lay, g1, behind="arr", n_arr=3):
    """neighbours outward on one side: nearest gap g1 (S_G1 label or "open"), then what is behind it"""
    w, s = LAYERS[lay]["w"], LAYERS[lay]["s"]
    if g1 == "open":
        return []
    lab = dict((x[0], x) for x in S_G1)[g1]
    g = lab[1] * s if lab[1] else lab[2]
    tail = {"arr": [(s, w)] * (n_arr - 1), "3s": [(3 * s, w), (s, w)], "1um": [(1.0, w), (s, w)], "lone": []}[behind]
    return [(g, w)] + tail


def sided_case(group, kind, lo, hi, d, sides, n_arr=3, Ls=None):
    wA, wB = LAYERS[lo]["w"], LAYERS[hi]["w"]
    sd = {k: side_seq(lo if k[0] == "A" else hi, "s", "arr", n_arr) for k in ("A+", "A-", "B+", "B-")}
    for k, (g1, beh) in sides.items():
        sd[k] = side_seq(lo if k[0] == "A" else hi, g1, beh or "arr", n_arr)
    c = dict(group=group, kind=kind, lo=lo, hi=hi, wA=wA, wB=wB,
             nbs={"A": nb_set(wA / 2, sd["A+"], sd["A-"]), "B": nb_set(wB / 2, sd["B+"], sd["B-"])})
    if kind == "par":
        c["d"] = d
    if Ls:
        c["Ls"] = list(Ls)
    return c


Q_G = ("s", "3s", "7s", "2.5um", "open")


def q_cases():
    C = {}
    sbs = round((LAYERS["li1"]["w"] + LAYERS["met1"]["w"]) / 2 + 0.25, 6)
    for lo, hi, d, dirs in (("li1", "met1", 0.0, "+"), ("li1", "met1", sbs, "+-"), ("met1", "met2", 0.0, "+")):
        tag = f"Q/par/{lo}-{hi}/d{d:g}"
        C[f"{tag}/base"] = sided_case("Q", "par", lo, hi, d, {})
        for dr in dirs:
            for ga in Q_G:
                for gb in Q_G:
                    if ga == "s" and gb == "s":
                        continue
                    C[f"{tag}/{dr}/A{ga}-B{gb}"] = sided_case("Q", "par", lo, hi, d, {"A" + dr: (ga, ""), "B" + dr: (gb, "")})
        for (pa, pb), (ma, mb) in ((("open", "open"), ("open", "open")), (("3s", "7s"), ("7s", "open")),
                                   (("2.5um", "s"), ("s", "3s"))):
            C[f"{tag}/both/+A{pa}-B{pb},-A{ma}-B{mb}"] = sided_case(
                "Q", "par", lo, hi, d, {"A+": (pa, ""), "B+": (pb, ""), "A-": (ma, ""), "B-": (mb, "")})
    return C


def z_cases():
    C = {}
    for n in (3, 6):
        C[f"Z/cross/met1-met2/nb{n}/base"] = sided_case("Z", "cross", "met1", "met2", 0, {}, n, (6.0, 8.0, 10.0))
        C[f"Z/cross/met1-met2/nb{n}/A+open"] = sided_case("Z", "cross", "met1", "met2", 0, {"A+": ("open", "")}, n,
                                                          (6.0, 8.0, 10.0))
    return C


def make_cases():
    C = {}
    pairs = [("li1", "met1"), ("met1", "met2"), ("met2", "met3"), ("met3", "met4")]
    for lo, hi in pairs:
        wl, wh = LAYERS[lo]["w"], LAYERS[hi]["w"]
        for tag, a, b in (("min", wl, wh), ("Awide", 4 * wl, wh), ("Bwide", wl, 4 * wh)):
            for arr in ("none", "min", "2x"):
                C[f"X/{lo}-{hi}/{tag}/arr-{arr}"] = dict(group="X", kind="cross", lo=lo, hi=hi, wA=a, wB=b, arr=arr)
    for lo, mid, hi in (("li1", "met1", "met2"), ("met1", "met2", "met3")):
        for m in ("none", "plane", "stripesA", "stripesB"):
            C[f"Y/{lo}-{hi}/{m}"] = dict(group="Y", kind="cross", lo=lo, hi=hi, wA=LAYERS[lo]["w"], wB=LAYERS[hi]["w"],
                                         mid=mid, midkind=m, arr="min")
    for lo, hi, tag, kb in (("met1", "met2", "min", 1), ("li1", "met1", "min", 1), ("met1", "met2", "Bwide", 4)):
        wa, wb = LAYERS[lo]["w"], kb * LAYERS[hi]["w"]
        edge = (wa + wb) / 2                       # centre offset where the wires stop overlapping
        for d in (0.0, 0.5 * edge, edge, edge + 0.1, edge + 0.25, edge + 0.5, edge + 1.0):
            C[f"P/{lo}-{hi}/{tag}/d{d:.3g}"] = dict(group="P", kind="par", lo=lo, hi=hi, wA=wa, wB=wb, d=round(d, 6))
    for lo, hi in (("met1", "met2"),):
        wl, wh = LAYERS[lo]["w"], LAYERS[hi]["w"]
        for nb in ("A", "B", "AB"):
            C[f"N/par/{lo}-{hi}/d0/nb{nb}"] = dict(group="N", kind="par", lo=lo, hi=hi, wA=wl, wB=wh, d=0.0, nb=nb)
            e = (wl + wh) / 2 + 0.25
            C[f"N/par/{lo}-{hi}/d{e:.3g}/nb{nb}"] = dict(group="N", kind="par", lo=lo, hi=hi, wA=wl, wB=wh, d=round(e, 6), nb=nb)
    C.update(d_cases())
    C.update(s_cases())
    C.update(q_cases())
    C.update(z_cases())
    return C


# The study's own cases name CapBench's layers (li1 .. met4).  On another stack only its geometry helpers are used
# (Interlayer_Gen.py, Arm_Study.py import build / nb_set / MARGIN), so the cases are left empty there.
CASES = make_cases() if all(l in LAYERS for l in ("li1", "met1", "met2", "met3", "met4")) else {}


def lengths(case):
    if "Ls" in case:
        return tuple(case["Ls"])
    return CROSS_L if case["kind"] == "cross" else (1.5, 3.0)


def box(x1, y1, x2, y2, layer, md):
    L = LAYERS[layer]
    return ([x1, y1, L["z"]], [x2, y2, L["z"] + L["t"]], md)


def build(case, L, mesh):
    lo, hi, wA, wB = case["lo"], case["hi"], case["wA"], case["wB"]
    m = min(mesh, min(wA, wB, LAYERS[lo]["t"], LAYERS[hi]["t"]) / 2)
    conds, env = {}, []
    if case["kind"] == "cross":       # A along x, B along y, crossing at the origin
        conds["A"] = [box(-L / 2, -wA / 2, L / 2, wA / 2, lo, m)]
        conds["B"] = [box(-wB / 2, -L / 2, wB / 2, L / 2, hi, m)]
        X1, X2, Y1, Y2 = -L / 2 - MARGIN, L / 2 + MARGIN, -L / 2 - MARGIN, L / 2 + MARGIN
        fine = (-1.0, -1.0, 1.0, 1.0)
    else:                             # both along x; B's centre shifted by d in y
        d = case["d"]
        conds["A"] = [box(0, -wA / 2, L, wA / 2, lo, m)]
        conds["B"] = [box(0, d - wB / 2, L, d + wB / 2, hi, m)]
        X1, X2, Y1, Y2 = -MARGIN, L + MARGIN, -wA / 2 - MARGIN, d + wB / 2 + MARGIN
        fine = (-0.5, -wA / 2 - 0.7, L + 0.5, d + wB / 2 + 0.7)
    arr = case.get("arr", "none")
    if case["kind"] == "cross" and arr != "none":   # arrays: NB parallel wires each side of A and of B
        for lay, w, along_x in ((lo, wA, True), (hi, wB, False)):
            wn, sp = LAYERS[lay]["w"], LAYERS[lay]["s"]
            pitch = (wn + sp) * (1 if arr == "min" else 2)
            for sg in (-1, 1):
                for k in range(1, NB + 1):
                    g = pitch - wn                       # edge gap: min spacing ("min") or pitch 2x ("2x")
                    c0 = sg * (w / 2 + g + wn / 2 + (k - 1) * pitch)
                    if along_x:
                        env.append(box(-L / 2, c0 - wn / 2, L / 2, c0 + wn / 2, lay, m))
                    else:
                        env.append(box(c0 - wn / 2, -L / 2, c0 + wn / 2, L / 2, lay, m))
        ext = NB * 2 * max(LAYERS[lo]["w"] + LAYERS[lo]["s"], LAYERS[hi]["w"] + LAYERS[hi]["s"]) + max(wA, wB)
        X1, X2, Y1, Y2 = min(X1, -ext - MARGIN), max(X2, ext + MARGIN), min(Y1, -ext - MARGIN), max(Y2, ext + MARGIN)
    if "nbs" in case:                 # group D: explicit neighbour lists (centre offset from the wire's centre, width)
        ext = 0.0
        for side, lay in (("A", lo), ("B", hi)):
            for c0, wn in case["nbs"][side]:
                ext = max(ext, abs(c0) + wn / 2)
                if case["kind"] == "cross" and side == "B":          # B runs along y: neighbours offset in x
                    env.append(box(c0 - wn / 2, -L / 2, c0 + wn / 2, L / 2, lay, m))
                else:                                                # along x: neighbours offset in y
                    yc = 0.0 if side == "A" else case.get("d", 0.0)
                    x1, x2 = (-L / 2, L / 2) if case["kind"] == "cross" else (0, L)
                    env.append(box(x1, yc + c0 - wn / 2, x2, yc + c0 + wn / 2, lay, m))
        if case["kind"] == "cross":
            X1, X2 = min(X1, -ext - MARGIN), max(X2, ext + MARGIN)
        Y1, Y2 = min(Y1, -ext - MARGIN), max(Y2, case.get("d", 0.0) + ext + MARGIN)
    nb = case.get("nb", "")
    for side in ("A", "B"):           # same-layer neighbours at minimum spacing on both sides
        if side not in nb:
            continue
        lay, w = (lo, wA) if side == "A" else (hi, wB)
        s, wn = LAYERS[lay]["s"], LAYERS[lay]["w"]
        (lo3, hi3, _), = conds[side]
        if (case["kind"] == "cross" and side == "B"):      # B runs along y: neighbours in x
            for sg in (-1, 1):
                x0 = sg * (w / 2 + s) + (0 if sg > 0 else -wn)
                env.append(box(x0, lo3[1], x0 + wn, hi3[1], lay, m))
        else:                                               # along x: neighbours in y
            yc = (lo3[1] + hi3[1]) / 2
            for sg in (-1, 1):
                y0 = yc + sg * (w / 2 + s) + (0 if sg > 0 else -wn)
                env.append(box(lo3[0], y0, hi3[0], y0 + wn, lay, m))
    if case.get("midkind", "none") != "none":
        mid = case["mid"]; Lm = LAYERS[mid]
        z1, z2 = Lm["z"], Lm["z"] + Lm["t"]
        h = min(z1 - (LAYERS[lo]["z"] + LAYERS[lo]["t"]), LAYERS[hi]["z"] - z2)
        if case["midkind"] == "plane":
            for lo3, hi3, md in G.graded_slab((X1, Y1), (X2, Y2), z1, z2, fine, max(2 * m, h / 3), max(8 * m, h)):
                env.append((lo3, hi3, md))
        else:                         # 50% stripes at minimum pitch, parallel to A (along x) or to B (along y)
            p, w = 2 * Lm["w"], Lm["w"]
            along_x = case["midkind"] == "stripesA"
            a1, a2 = (Y1, Y2) if along_x else (X1, X2)
            k = int(np.floor(a1 / p))
            while k * p < a2:
                c1 = k * p - w / 2          # stripes centred on the grid lines: one sits under the crossing
                if along_x:
                    env.append(([X1, c1, z1], [X2, c1 + w, z2], max(m, 0.1)))
                else:
                    env.append(([c1, Y1, z1], [c1 + w, Y2, z2], max(m, 0.1)))
                k += 1
    # substrate
    hsub = LAYERS[lo]["z"] - SUB_Z[1]
    conds["SUB"] = G.graded_slab((X1, Y1), (X2, Y2), SUB_Z[0], SUB_Z[1], fine, max(2 * m, hsub / 3), max(8 * m, hsub))
    if env:
        conds["ENV"] = env
    return ([X1, Y1, SUB_Z[0]], [X2, Y2, MEDIA[-1][2]]), conds


def settings(a):
    return types.SimpleNamespace(mesh=0.3 if a.smoke else a.mesh, diel_mesh=1.0 if a.smoke else a.diel_mesh,
                                 margin=1.0, depth=None, tol=1e-3, uniform=None)


def key(cid, L, a):
    st = settings(a)
    blob = json.dumps([CASES[cid], L, st.mesh, st.diel_mesh, MEDIA, LAYERS, SUB_Z, MARGIN, NB], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def run_one(task):
    cid, L, a = task
    import Fc_Cap3d as F
    st = settings(a)
    win, conds = build(CASES[cid], L, st.mesh)
    t0 = time.time()
    p, _, _ = F.build_geometry(win, MEDIA, conds, st, cid)
    C = np.array(p.solve()) * 1e9
    n = [x.split("%")[0] for x in p.conductors()]
    iA = n.index("A")
    return dict(case=cid, L=L, key=key(cid, L, a), AB=float(-C[iA, n.index("B")]),
                rowA={x: float(-C[iA, j]) for j, x in enumerate(n) if j != iA}, sec=time.time() - t0)


def load(path):
    out = {}
    if os.path.exists(path):
        for l in open(path):
            if l.strip():
                r = json.loads(l); out[r["key"]] = r
    return out


def growth(cid, res, a):
    rs = [res.get(key(cid, L, a)) for L in lengths(CASES[cid])]
    return rs[1]["AB"] / rs[0]["AB"] - 1 if all(rs) and rs[0]["AB"] > 0 else float("nan")


def value(cid, res, a):
    c = CASES[cid]
    Ls = lengths(c)
    rs = [res.get(key(cid, L, a)) for L in Ls]
    if not all(rs):
        return None
    if c["kind"] == "cross":
        return rs[-1]["AB"]                       # the longer length
    return (rs[1]["AB"] - rs[0]["AB"]) / (Ls[1] - Ls[0])


def pex_today(c):
    """what pex computes now: eps 3.9 x overlap / gap, adjacent layers only (per crossing or per um)"""
    if ORDER.index(c["hi"]) - ORDER.index(c["lo"]) != 1:
        return 0.0
    g = gap(c["lo"], c["hi"])
    if c["kind"] == "cross":
        return EPS0 * 3.9 * c["wA"] * c["wB"] / g
    ov = max(0.0, min(c["wA"] / 2, c["d"] + c["wB"] / 2) - max(-c["wA"] / 2, c["d"] - c["wB"] / 2))
    return EPS0 * 3.9 * ov / g


def band_density(case, side, R):
    """metal fraction (union length; the neighbours run the full length) in bands of width R each side of the wire"""
    hw = (case["wA"] if side == "A" else case["wB"]) / 2
    tot = 0.0
    for b1, b2 in ((hw, hw + R), (-hw - R, -hw)):
        iv = sorted((max(b1, c - w / 2), min(b2, c + w / 2)) for c, w in case["nbs"][side])
        cur = None
        for x1, x2 in iv:
            if x2 <= x1:
                continue
            if cur and x1 <= cur[1]:
                cur[1] = max(cur[1], x2)
            else:
                if cur:
                    tot += cur[1] - cur[0]
                cur = [x1, x2]
        if cur:
            tot += cur[1] - cur[0]
    return tot / (2 * R)


def near_gap(case, side):
    """mean over the two sides of the edge gap to the nearest neighbour (capped at the 4x-pitch gap)"""
    lay = case["lo"] if side == "A" else case["hi"]
    w, s = LAYERS[lay]["w"], LAYERS[lay]["s"]
    cap = max(KS) * (w + s) - w
    hw = (case["wA"] if side == "A" else case["wB"]) / 2
    gs = []
    for sg in (1, -1):
        g = [sg * c - wn / 2 - hw for c, wn in case["nbs"][side] if sg * c > 0]
        gs.append(min(min(g), cap) if g else cap)
    return sum(gs) / 2


def interp1(xs, ys, x):
    o = sorted(zip(xs, ys))
    xs, ys = [p[0] for p in o], [p[1] for p in o]
    x = min(max(x, xs[0]), xs[-1])
    for i in range(len(xs) - 1):
        if x <= xs[i + 1]:
            t = (x - xs[i]) / (xs[i + 1] - xs[i]) if xs[i + 1] > xs[i] else 0.0
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]


def predict(kind, case, v, measure):
    """interpolate the regular D grid at this case's (measure A, measure B); measure(case, side) -> float"""
    grid = {(kA, kB): v.get(f"D/{kind}/reg/A{kA}-B{kB}") for kA in KS for kB in KS}
    if any(x is None for x in grid.values()):
        return None
    xa = {kA: measure(CASES[f"D/{kind}/reg/A{kA}-B1"], "A") for kA in KS}
    xb = {kB: measure(CASES[f"D/{kind}/reg/A1-B{kB}"], "B") for kB in KS}
    ma, mb = measure(case, "A"), measure(case, "B")
    col = [interp1([xa[kA] for kA in KS], [grid[(kA, kB)] for kA in KS], ma) for kB in KS]
    return interp1([xb[kB] for kB in KS], col, mb)


def d_summary(v, res, a):
    if not any(v.get(k) is not None for k in CASES if k.startswith("D/")):
        return
    print("\nD: can a density number replace the neighbours?  met1 x met2, minimum widths")
    for kind, unit in (("cross", "fF per crossing, at 6 um"), ("par", "fF/um, d = 0")):
        print(f"\n  {kind}: regular arrays ({unit}); rows = A's pitch, columns = B's pitch (x min pitch)")
        print("        " + "".join(f"{'B ' + str(kB) + 'x':>10}" for kB in KS))
        for kA in KS:
            row = [v.get(f"D/{kind}/reg/A{kA}-B{kB}") for kB in KS]
            print(f"   A {kA}x " + "".join(f"{x:10.5f}" if x is not None else f"{'-':>10}" for x in row))
        measures = [(f"dens R={R:g}", (lambda R: lambda c, s: band_density(c, s, R))(R)) for R in RS] + \
                   [("near gap", near_gap)]
        irr = [k for k in CASES if k.startswith(f"D/{kind}/irr/") and v.get(k) is not None]
        if not irr:
            continue
        print(f"\n  {kind}: irregular cases, true value and prediction error of each measure")
        print(f"   {'case':<24}{'true':>9}" + "".join(f"{n:>13}" for n, _ in measures))
        errs = {n: [] for n, _ in measures}
        for cid in irr:
            line = f"   {cid.split('/irr/')[1]:<24}{v[cid]:9.5f}"
            for n, f in measures:
                p = predict(kind, CASES[cid], v, f)
                if p is None:
                    line += f"{'-':>13}"; continue
                e = 100 * (p / v[cid] - 1); errs[n].append(e)
                line += f"{e:+12.1f}%"
            print(line)
        print(f"   {'mean |err|':<33}" + "".join(f"{np.mean(np.abs(errs[n])):12.1f}%" if errs[n] else f"{'-':>13}"
                                               for n, _ in measures))
        print(f"   {'worst |err|':<33}" + "".join(f"{np.max(np.abs(errs[n])):12.1f}%" if errs[n] else f"{'-':>13}"
                                                for n, _ in measures))
        gr = [growth(k, res, a) for k in CASES if k.startswith("D/cross/") and v.get(k) is not None] if kind == "cross" else []
        if gr:
            print(f"   crossing growth 4 -> 6 um: max {100 * np.nanmax(gr):+.1f}%  (large = not converged)")
    x, d = v.get("X/met1-met2/min/arr-min"), v.get("D/cross/reg/A1-B1")
    if x and d:
        print(f"\n  check: D/cross/reg/A1-B1 {d:.5f} vs the same array in group X {x:.5f} ({100 * (d / x - 1):+.1f}%; "
              f"only the window size differs)")
    print("\n  densities of the irregular cases (A, B) at R = 1 um, and nearest gaps (um):")
    for cid in [k for k in CASES if k.startswith("D/cross/irr/")]:
        c = CASES[cid]
        print(f"   {cid.split('/irr/')[1]:<24} dens {band_density(c, 'A', 1.0):.2f} / {band_density(c, 'B', 1.0):.2f}"
              f"   gap {near_gap(c, 'A'):.2f} / {near_gap(c, 'B'):.2f}")


def s_summary(v, res, a):
    tags = []
    for k in CASES:
        if k.startswith("S/"):
            t = k.rsplit("/", 2)[0] if "/2side/" not in k and not k.endswith("/base") else None
            t = "/".join(k.split("/")[:4 if "/par/" in k else 3])
            if t not in tags:
                tags.append(t)
    if not any(v.get(k) is not None for k in CASES if k.startswith("S/")):
        return
    print("\nS: per-side factors.  phi = C / C(all four sides at min pitch).  Three sides at min pitch, one varied"
          "\n   (g1 = nearest edge gap; behind it: arr = array continues, 3s / 1um = gap to the next one, lone = nothing)")
    tok = {"open": "open", "lone": "s-lone"}
    for t in tags:
        base = v.get(f"{t}/base")
        kind = t.split("/")[1]
        unit = "fF per crossing" if kind == "cross" else "fF/um"
        print(f"\n  {t}: base {base:.5f} {unit}" if base else f"\n  {t}: base not solved yet")
        if not base:
            continue
        for side in ("A+", "A-", "B+", "B-"):
            ks = [k for k in CASES if k.startswith(f"{t}/{side}/")]
            if not ks:
                continue
            full = any(k.endswith("-1um") or k.endswith("3s-lone") for k in ks)
            if full or kind == "par" and any(k.endswith("3s-lone") for k in ks):
                behinds = [b for b in S_BEHIND if any(k.endswith(f"-{b}") for k in ks)]
                print(f"    {side} side: phi by nearest gap (rows) and what is behind it (columns)")
                print("      " + f"{'g1':<8}" + "".join(f"{b:>9}" for b in behinds))
                for g in S_G1:
                    cells = []
                    for b in behinds:
                        x = base if (g[0] == "s" and b == "arr") else v.get(f"{t}/{side}/{g[0]}-{b}")
                        cells.append(f"{x / base:9.2f}" if x is not None else f"{'':>9}")
                    if any(c.strip() for c in cells):
                        print("      " + f"{g[0]:<8}" + "".join(cells))
                o = v.get(f"{t}/{side}/open")
                print("      " + f"{'open':<8}" + (f"{o / base:9.2f}" if o is not None else f"{'-':>9}"))
            else:
                line = f"    {side} side:"
                for k in ks:
                    if v.get(k) is not None:
                        line += f"   {k.split('/')[-1]} {v[k] / base:.2f}"
                print(line)
        two = [k for k in CASES if k.startswith(f"{t}/2side/")]
        if two:
            print("    two sides at once: true phi vs the product of the single-side phis")
        for k in two:
            if v.get(k) is None:
                continue
            prod = 1.0
            for part in k.split("/")[-1].split(","):
                sd, spec = part[:2], part[2:]
                spec = tok.get(spec, spec + "-arr" if spec in ("3s", "7s") else spec)
                single = None
                for cand in (sd, sd.replace("-", "+")):
                    single = v.get(f"{t}/{cand}/{spec}")
                    if single is not None:
                        break
                prod = prod * single / base if single is not None and prod is not None else None
            tr = v[k] / base
            print(f"      {k.split('/')[-1]:<18} true {tr:6.2f}   product " +
                  (f"{prod:6.2f}  ({100 * (prod / tr - 1):+.1f}%)" if prod else "  -"))
        if kind == "cross":
            gr = [growth(k, res, a) for k in CASES if k.startswith(t + "/") and v.get(k) is not None]
            print(f"    growth 6 -> 8 um: median {100 * np.nanmedian(gr):+.1f}%, max {100 * np.nanmax(gr):+.1f}%")


def q_summary(v, res, a):
    if not any(v.get(k) is not None for k in CASES if k.startswith("Q/")):
        return
    print("\nQ: parallel runs, per direction.  psi = C / C(all min).  rows = gap on A's layer, columns = gap on B's layer"
          "\n   (same direction); the other direction at min pitch")
    tags = []
    for k in CASES:
        if k.startswith("Q/"):
            t = "/".join(k.split("/")[:4])
            if t not in tags:
                tags.append(t)
    for t in tags:
        base = v.get(f"{t}/base")
        if not base:
            print(f"\n  {t}: base not solved yet"); continue
        print(f"\n  {t}: base {base:.5f} fF/um")
        psi = {}
        for dr in "+-":
            if not any(k.startswith(f"{t}/{dr}/") for k in CASES):
                continue
            name = {"+": "+ direction", "-": "- direction"}[dr]
            if "d0/" not in t + "/":
                name += " (toward B)" if dr == "+" else " (away from B)"
            print(f"    {name}")
            hdr = "A \\ B"
            print("      " + f"{hdr:<8}" + "".join(f"{g:>9}" for g in Q_G))
            for ga in Q_G:
                cells = ""
                for gb in Q_G:
                    x = base if ga == gb == "s" else v.get(f"{t}/{dr}/A{ga}-B{gb}")
                    if x is not None:
                        psi[(dr, ga, gb)] = x / base
                    cells += f"{x / base:9.2f}" if x is not None else f"{'-':>9}"
                print("      " + f"{ga:<8}" + cells)
            # how far off would 'add the two layers' and 'multiply' be, at the corner cases
            for ga, gb in (("open", "open"), ("7s", "7s"), ("3s", "3s")):
                tr, pa, pb = psi.get((dr, ga, gb)), psi.get((dr, ga, "s")), psi.get((dr, "s", gb))
                if tr and pa and pb:
                    print(f"      A {ga} & B {gb}: true {tr:.2f}   product {pa * pb:.2f} ({100 * (pa * pb / tr - 1):+.0f}%)"
                          f"   sum {1 + (pa - 1) + (pb - 1):.2f} ({100 * ((pa + pb - 1) / tr - 1):+.0f}%)")
        both = [k for k in CASES if k.startswith(f"{t}/both/")]
        if both:
            print("    both directions varied: true vs 1 + (psi+ - 1) + (psi- - 1)")
        for k in both:
            if v.get(k) is None:
                continue
            spec = k.split("/both/")[1]
            p_, m_ = spec.split(",")
            pa, pb = p_[2:].split("-B"); ma, mb = m_[2:].split("-B")
            dm = "-" if any(kk.startswith(f"{t}/-/") for kk in CASES) else "+"   # symmetric case: - uses the + grid
            sp, sm = psi.get(("+", pa, pb)), psi.get((dm, ma, mb))
            tr = v[k] / base
            if sp and sm:
                pr = 1 + (sp - 1) + (sm - 1)
                print(f"      {spec:<34} true {tr:5.2f}   predicted {pr:5.2f}  ({100 * (pr / tr - 1):+.1f}%)")
            else:
                print(f"      {spec:<34} true {tr:5.2f}   (grid not complete)")


def z_summary(v, res, a):
    ks = [k for k in CASES if k.startswith("Z/")]
    if not any(res.get(key(k, L, a)) for k in ks for L in lengths(CASES[k])):
        return
    print("\nZ: does the all-min crossing settle?  C (fF) by wire length; met1 x met2")
    Ls = lengths(CASES[ks[0]])
    print("  " + f"{'case':<32}" + "".join(f"{f'{L:g} um':>10}" for L in Ls) + "   phi(open) at each length")
    for k in ks:
        rs = [res.get(key(k, L, a)) for L in Ls]
        line = "  " + f"{k[2:]:<32}" + "".join(f"{r['AB']:10.5f}" if r else f"{'-':>10}" for r in rs)
        if k.endswith("A+open"):
            bk = k.replace("A+open", "base")
            bs = [res.get(key(bk, L, a)) for L in Ls]
            line += "   " + "  ".join(f"{r['AB'] / b['AB']:.2f}" if r and b else "-" for r, b in zip(rs, bs))
        print(line)


def summary(a):
    res = load(a.out)
    v = {cid: value(cid, res, a) for cid in CASES}
    if not any(x is not None for x in v.values()):
        print("nothing solved yet"); return
    print("X: one orthogonal crossing, adjacent layers (fF), at wire length 6 um.  growth = C(6 um) / C(4 um) - 1"
          "\n   (small growth = converged).  pex today = eps 3.9 x wA x wB / gap")
    print(f"  {'case':<34}{'C':>9}{'growth':>8}{'pex today':>11}{'C / pex':>9}")
    for cid in [k for k in CASES if k.startswith("X/")]:
        if v[cid] is not None:
            p = pex_today(CASES[cid])
            g = growth(cid, res, a)
            print(f"  {cid:<34}{v[cid]:9.5f}{100 * g:+7.1f}%{p:11.5f}{v[cid] / p:9.1f}")
    print("\nY: one crossing, two layers apart (fF).  pex today = 0.  ratio = vs the same crossing with nothing between")
    for cid in [k for k in CASES if k.startswith("Y/")]:
        if v[cid] is not None:
            ref = v.get(cid.rsplit("/", 1)[0] + "/none")
            print(f"  {cid:<26}{v[cid]:9.5f}" + (f"   ratio {v[cid] / ref:.3f}" if ref else ""))
            if cid.endswith("/none"):
                adj = [k for k in CASES if k.startswith("X/") and k.endswith("/min/arr-min") and CASES[k]["lo"] == CASES[cid]["lo"]]
                if adj and v.get(adj[0]):
                    print(f"  {'':<26}{'':9}   (= {v[cid] / v[adj[0]]:.2f} x the adjacent-layer crossing {adj[0]})")
    print("\nP: parallel wires on adjacent layers, B's centre shifted by d (fF/um).  edge = (wA + wB) / 2: no overlap beyond")
    for grp in sorted({k.rsplit("/", 1)[0] for k in CASES if k.startswith("P/")}):
        print(f"  {grp}")
        for cid in [k for k in CASES if k.startswith(grp + "/")]:
            c = CASES[cid]
            if v[cid] is not None:
                p = pex_today(c)
                print(f"     d {c['d']:<7.3g}{v[cid]:9.5f}   pex today {p:9.5f}" + (f"   x{v[cid] / p:5.2f}" if p > 1e-9 else "   (pex: 0)"))
    print("\nN: same-layer neighbours at minimum spacing (ratio = vs the case without neighbours)")
    for cid in [k for k in CASES if k.startswith("N/")]:
        c = CASES[cid]
        if v[cid] is None:
            continue
        if True:
            ref = next((v[k] for k in CASES if k.startswith("P/met1-met2/min/") and abs(CASES[k]["d"] - c["d"]) < 1e-6), None)
            if ref is None:   # offset not in group P: no reference
                ref = None
        print(f"  {cid:<30}{v[cid]:9.5f}" + (f"   ratio {v[cid] / ref:.3f}" if ref else "   (no matching P case)"))
    d_summary(v, res, a)
    s_summary(v, res, a)
    q_summary(v, res, a)
    z_summary(v, res, a)
    t = sum(r["sec"] for r in res.values())
    print(f"\n{len(res)} solves, {t / 60:.1f} core-minutes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default=None, help="X, Y, P, N, D, S, Q, Z or a comma list")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--mesh", type=float, default=0.08)
    ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.out = a.out or os.path.join(HERE, "Interlayer_Study_Smoke.jsonl" if a.smoke else "Interlayer_Study.jsonl")
    groups = set(a.group.split(",")) if a.group else {"X", "Y", "P", "N", "D", "S", "Q", "Z"}
    want = [k for k, c in CASES.items() if c["group"] in groups]
    if a.list:
        for k in want:
            print(k)
        print(f"{len(want)} cases, {sum(len(lengths(CASES[k])) for k in want)} solves"); sys.exit()
    if a.summary:
        summary(a); sys.exit()
    done = load(a.out)
    tasks = [(k, L, a) for k in want for L in lengths(CASES[k]) if key(k, L, a) not in done]
    tasks.sort(key=lambda t: ("mid" in CASES[t[0]] and CASES[t[0]]["midkind"] != "none", t[1]), reverse=True)
    print(f"{len(want)} cases, {len(tasks)} solves to run, {a.jobs} at a time -> {a.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        for n, f in enumerate(cf.as_completed([ex.submit(run_one, t) for t in tasks]), 1):
            r = f.result()
            with open(a.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  [{n}/{len(tasks)}] {r['case']:<30} L={r['L']:.2f}  C_AB={r['AB']:.5f}  {r['sec']:.0f} s  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    summary(a)