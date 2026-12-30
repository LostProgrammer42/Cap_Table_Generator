#!/usr/bin/env python3
"""Coupling between wires two or three layers apart with the layer(s) between empty (Study B, Dec 26).

pex couples only the same layer and adjacent layers.  On a sparse layout a wire also couples strongly to metal two
or three layers down when the layers between are empty there: a met3 wire over a met1 plane couples 0.048 fF/um to
it (over a li1 plane 0.037), more than to its same-layer neighbour.  This study gives that coupling for the stack's
layer pairs 2 and 3 apart (lower wire A, upper wire B, nothing on the layers between).

Cases per layer pair:
  PAR   both wires along x, centre lines D apart sideways (D = 0: centred; then edges 0, 0.5, 1, 2, 3 um apart),
        widths (1,1) (3,1) (1,3) (3,3) x minimum; fF per um of run from lines LP1 / LP2 long.
  PARN  PAR at widths (1,1) and D = 0, 1, 3 um edge gap, with one neighbour each side of A (or of B) on its own layer
        at 1x / 3x minimum spacing or 1 um -> the neighbour factor psi (C with neighbours / C without).
  X     A along x, B along y over its middle, each LX long: fF per crossing; widths as PAR.
  XN    X at widths (1,1) with neighbours each side of A (or of B), as PARN.
Mesh coarser than the adjacent-layer study (the wires are >= 1.5 um apart): metal MESH, dielectric DIEL_MESH.

Table (pex SKIPLAYER_FILE, SKIPLAYER ON):
    SKIPPAR <lower> <upper> WA <w> WB <w>      rows: <centre distance um> <fF/um>
    SKIPX <lower> <upper>                      rows: <wA> <wB> <fF per crossing>
    SKIPPSI <lower> <upper> WIRE LOWER|UPPER KIND PAR|X     rows: <gap um or -1 = none> <centre distance> <factor>
    END after each block.

    python3 Crossings/Skip_Layer_Study.py --list
    python3 Crossings/Skip_Layer_Study.py --jobs 8
    python3 Crossings/Skip_Layer_Study.py --summary
    python3 Crossings/Skip_Layer_Study.py --write Skiplayer_X.cfg
Results: Skip_Layer_Study.jsonl (one line per solve; safe to stop and rerun).  Dec 31: each line also has B's row
(rowB) and both totals (selfA, selfB), for the ground side of the skip-layer term (Ground_Skip_Study.py).
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, os, sys, time, types
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Captable_Gen as G

OUT = G.Stack.result_path("Skip_Layer_Study.jsonl", HERE)
LAYERS, ORDER, STACK = G.LAYERS, G.ORDER, G.STACK
WIDTHS = ((1, 1), (3, 1), (1, 3), (3, 3))
EDGES = (0.0, 0.5, 1.0, 2.0, 3.0)          # PAR: edge gaps sideways (um) after the centred case
PSI_EDGES = (0.0, 1.0, 3.0)                # PARN: centred, then these edge gaps
PSI_GAPS = (("s", 1), ("3s", 3), ("1um", None))
LP1, LP2, LX = 8.0, 16.0, 12.0
MESH, DIEL_MESH = 0.1, 0.4
VERSION = 1


def pairs():
    """the stack's SKIPLAYER_PAIRS (lower, upper): layers 2 or 3 apart"""
    return list(STACK.SKIPLAYER_PAIRS)


def gap_um(lay, g):
    return LAYERS[lay]["s"] * g[1] if g[1] is not None else 1.0


def make_cases():
    C = {}
    for lo, hi in pairs():
        p = f"{lo}-{hi}"
        for wa, wb in WIDTHS:
            for e in ("centre",) + EDGES:
                C[f"{p}/PAR/w{wa}{wb}/e{e}"] = dict(kind="PAR", lo=lo, hi=hi, wa=wa, wb=wb, e=e, nb=None, g=None)
            C[f"{p}/X/w{wa}{wb}"] = dict(kind="X", lo=lo, hi=hi, wa=wa, wb=wb, e=None, nb=None, g=None)
        for wire in ("LOWER", "UPPER"):
            for g in PSI_GAPS:
                for e in ("centre",) + PSI_EDGES[1:]:
                    C[f"{p}/PARN/{wire}/{g[0]}/e{e}"] = dict(kind="PAR", lo=lo, hi=hi, wa=1, wb=1, e=e, nb=wire, g=g[0])
                C[f"{p}/XN/{wire}/{g[0]}"] = dict(kind="X", lo=lo, hi=hi, wa=1, wb=1, e=None, nb=wire, g=g[0])
    return C


CASES = make_cases()


def lengths(c):
    return (LP1, LP2) if c["kind"] == "PAR" else (LX,)


def centre_distance(c):
    wa, wb = c["wa"] * LAYERS[c["lo"]]["w"], c["wb"] * LAYERS[c["hi"]]["w"]
    return 0.0 if c["e"] == "centre" else c["e"] + (wa + wb) / 2


def key(cid, L, a):
    blob = json.dumps(["SKIP", VERSION, CASES[cid], round(L, 6), MESH, DIEL_MESH, a.margin, a.tol, G.MEDIA, G.LAYERS,
                       G.SUB_Z], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def build(c, L):
    """conductors: A (lower), B (upper), NB (the neighbours, if any), SUB (substrate plate)"""
    la, lb = LAYERS[c["lo"]], LAYERS[c["hi"]]
    wa, wb = c["wa"] * la["w"], c["wb"] * lb["w"]
    conds = {}
    m = MESH
    if c["kind"] == "PAR":
        d = centre_distance(c)
        ya, yb = 0.0, d                                   # centre lines
        conds["A"] = [([0, ya - wa / 2, la["z"]], [L, ya + wa / 2, la["z"] + la["t"]], min(m, wa / 2))]
        conds["B"] = [([0, yb - wb / 2, lb["z"]], [L, yb + wb / 2, lb["z"] + lb["t"]], min(m, wb / 2))]
        span = (0, L, min(ya - wa / 2, yb - wb / 2), max(ya + wa / 2, yb + wb / 2))
    else:
        h = L / 2
        conds["A"] = [([-h, -wa / 2, la["z"]], [h, wa / 2, la["z"] + la["t"]], min(m, wa / 2))]
        conds["B"] = [([-wb / 2, -h, lb["z"]], [wb / 2, h, lb["z"] + lb["t"]], min(m, wb / 2))]
        span = (-h, h, -h, h)
    if c["nb"]:
        lay = la if c["nb"] == "LOWER" else lb
        w = wa if c["nb"] == "LOWER" else wb
        gap = gap_um(c["lo"] if c["nb"] == "LOWER" else c["hi"], [p for p in PSI_GAPS if p[0] == c["g"]][0])
        nb = []
        if c["kind"] == "PAR":
            yc = 0.0 if c["nb"] == "LOWER" else centre_distance(c)
            for sgn in (-1, 1):
                y1 = yc + sgn * (w / 2 + gap) if sgn > 0 else yc - w / 2 - gap - w
                nb.append(([0, y1, lay["z"]], [L, y1 + w, lay["z"] + lay["t"]], min(m, w / 2)))
        else:
            h = L / 2
            for sgn in (-1, 1):
                o1 = w / 2 + gap if sgn > 0 else -w / 2 - gap - w
                if c["nb"] == "LOWER":       # A runs along x: neighbours beside it in y
                    nb.append(([-h, o1, lay["z"]], [h, o1 + w, lay["z"] + lay["t"]], min(m, w / 2)))
                else:                        # B runs along y: neighbours beside it in x
                    nb.append(([o1, -h, lay["z"]], [o1 + w, h, lay["z"] + lay["t"]], min(m, w / 2)))
        conds["NB"] = nb
    x1, x2, y1, y2 = span
    M = 2.0 + (lb["z"] - la["z"])
    X1, X2, Y1, Y2 = x1 - M, x2 + M, y1 - M, y2 + M
    hsub = la["z"] - G.SUB_Z[1]
    conds["SUB"] = G.graded_slab((X1, Y1), (X2, Y2), *G.SUB_Z, (x1 - hsub, y1 - hsub, x2 + hsub, y2 + hsub),
                                 max(0.3, hsub / 3), max(1.0, hsub))
    window = ([X1, Y1, G.SUB_Z[0]], [X2, Y2, G.MEDIA[-1][2]])
    return window, conds


def run_one(task):
    cid, L, a = task
    import Fc_Cap3d
    c = CASES[cid]
    st = types.SimpleNamespace(mesh=MESH, diel_mesh=DIEL_MESH, margin=a.margin, depth=None, tol=a.tol, uniform=None)
    window, conds = build(c, L)
    t0 = time.time()
    p, names, nrect = Fc_Cap3d.build_geometry(window, G.MEDIA, conds, st, cid)
    C = np.array(p.solve()) * 1e-6 * 1e15
    fn = [n.split("%")[0] for n in p.conductors()]
    iA, iB = fn.index("A"), fn.index("B")
    row = {n: float(-C[iA, j]) for j, n in enumerate(fn) if j != iA}
    rowB = {n: float(-C[iB, j]) for j, n in enumerate(fn) if j != iB}    # Dec 31: B's row and both totals too
    return dict(case=cid, L=L, key=key(cid, L, a), AB=row["B"], rowA=row, rowB=rowB, selfA=float(C[iA, iA]),
                selfB=float(C[iB, iB]), rects=nrect, sec=time.time() - t0)


def load(path):
    res = {}
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                print(f"warning: {path}: skipped a broken line", file=sys.stderr); continue
            res[r["key"]] = r
    return res


def value(cid, res, a):
    """PAR: fF/um (difference of the two lengths); X: fF per crossing"""
    c = CASES[cid]
    rs = [res.get(key(cid, L, a)) for L in lengths(c)]
    if None in rs:
        return None
    return (rs[1]["AB"] - rs[0]["AB"]) / (LP2 - LP1) if c["kind"] == "PAR" else rs[0]["AB"]


def tables(res, a):
    par, cross, psi = {}, {}, {}
    for lo, hi in pairs():
        p = f"{lo}-{hi}"
        for wa, wb in WIDTHS:
            rows = []
            for e in ("centre",) + EDGES:
                v = value(f"{p}/PAR/w{wa}{wb}/e{e}", res, a)
                if v is not None:
                    rows.append((centre_distance(CASES[f"{p}/PAR/w{wa}{wb}/e{e}"]), v))
            if len(rows) >= 2:
                par[(lo, hi, wa * LAYERS[lo]["w"], wb * LAYERS[hi]["w"])] = rows
            v = value(f"{p}/X/w{wa}{wb}", res, a)
            if v is not None:
                cross.setdefault((lo, hi), []).append((wa * LAYERS[lo]["w"], wb * LAYERS[hi]["w"], v))
        for wire in ("LOWER", "UPPER"):
            rows = []
            for g in PSI_GAPS:
                gum = gap_um(lo if wire == "LOWER" else hi, g)
                for e in ("centre",) + PSI_EDGES[1:]:
                    base = value(f"{p}/PAR/w11/e{e}", res, a)
                    v = value(f"{p}/PARN/{wire}/{g[0]}/e{e}", res, a)
                    if base and v is not None:
                        rows.append((gum, centre_distance(CASES[f"{p}/PARN/{wire}/{g[0]}/e{e}"]), v / base))
            if rows:
                psi[(lo, hi, wire, "PAR")] = rows
            rows = []
            for g in PSI_GAPS:
                base, v = value(f"{p}/X/w11", res, a), value(f"{p}/XN/{wire}/{g[0]}", res, a)
                if base and v is not None:
                    rows.append((gap_um(lo if wire == "LOWER" else hi, g), 0.0, v / base))
            if rows:
                psi[(lo, hi, wire, "X")] = rows
    return par, cross, psi


def write(path, res, a):
    par, cross, psi = tables(res, a)
    L = [f"# Coupling between layers 2 and 3 apart, the layers between empty (Skip_Layer_Study.py) -- {STACK.NAME} stack",
         "# SKIPPAR: fF per um of parallel run vs centre-line distance; SKIPX: fF per crossing; SKIPPSI: factor for",
         "# same-layer neighbours each side of one wire (gap um; -1 = none), by centre distance.", ""]
    for (lo, hi, wa, wb), rows in sorted(par.items()):
        L.append(f"SKIPPAR {lo} {hi} WA {wa:g} WB {wb:g}")
        L += [f"  {d:<8.4g} {v:.8g}" for d, v in rows]
        L.append("END")
    for (lo, hi), rows in sorted(cross.items()):
        L.append(f"SKIPX {lo} {hi}")
        L += [f"  {wa:<6g} {wb:<6g} {v:.8g}" for wa, wb, v in rows]
        L.append("END")
    for (lo, hi, wire, kind), rows in sorted(psi.items()):
        L.append(f"SKIPPSI {lo} {hi} WIRE {wire} KIND {kind}")
        L += [f"  {g:<6g} {d:<8.4g} {v:.6f}" for g, d, v in rows]
        L.append("END")
    open(path, "w").write("\n".join(L) + "\n")
    print(f"wrote {path}: {len(par)} SKIPPAR, {len(cross)} SKIPX, {len(psi)} SKIPPSI blocks")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--write", default=None)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--margin", type=float, default=1.0); ap.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args()
    if a.list:
        print("pairs:", " ".join(f"{lo}-{hi}" for lo, hi in pairs()))
        print(f"{len(CASES)} cases, {sum(len(lengths(c)) for c in CASES.values())} solves"); sys.exit()
    res = load(a.out)
    if a.write:
        write(a.write, res, a); sys.exit()
    if a.summary:
        par, cross, psi = tables(res, a)
        for (lo, hi, wa, wb), rows in sorted(par.items()):
            if wa == LAYERS[lo]["w"] and wb == LAYERS[hi]["w"]:
                print(f"  {lo}-{hi} PAR min widths: " + "  ".join(f"D {d:.2f}: {v:.4f}" for d, v in rows))
        for (lo, hi), rows in sorted(cross.items()):
            print(f"  {lo}-{hi} X: " + "  ".join(f"{wa:g}x{wb:g}: {v:.4f}" for wa, wb, v in rows))
        for (lo, hi, wire, kind), rows in sorted(psi.items()):
            print(f"  {lo}-{hi} psi {wire} {kind}: " + "  ".join(f"g {g:g} D {d:.2f}: {v:.3f}" for g, d, v in rows))
        sys.exit()
    tasks = [(cid, L, a) for cid, c in CASES.items() for L in lengths(c) if key(cid, L, a) not in res]
    tasks = G.Stack.pending(tasks, lambda t: t[0])
    tasks.sort(key=lambda t: t[1], reverse=True)
    print(f"{len(CASES)} cases, {len(tasks)} solves to run, {a.jobs} at a time -> {a.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        futs = [ex.submit(run_one, tk) for tk in tasks]
        for n, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            with open(a.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  [{n}/{len(tasks)}] {r['case']:<34} L={r['L']:.1f}  C_AB={r['AB']:.5f} fF  {r['sec']:.0f} s"
                  f"   ({time.time() - t0:.0f} s elapsed)", flush=True)