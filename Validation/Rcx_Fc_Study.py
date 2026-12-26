#!/usr/bin/env python3
"""OpenRCX calibration on CapBench's stack: solve OpenRCX's own test patterns (bench_wires) in FastCap2 and write
the reference SPEF that OpenRCX turns into its rules deck (bench_read_spef + write_rules).

Same solver and stack as SAMPEX's tables (Captable_Gen.py: MEDIA, LAYERS, substrate plate), so both tools get
identical reference data.

What OpenRCX takes from the reference SPEF (OpenROAD rcx/src/extBenchDB.cpp): for each measured wire, its coupling
to the other pattern wires and its ground capacitance (coupling to the "context" wires is moved to ground), each
divided by the wire's length.  So here:
  - every pattern is solved with its pattern wires as separate conductors, and the substrate plate + all context
    wires (the rows of crossing wires that stand for metal below / above) as ONE ground conductor
  - each pattern is cut to a short slice along the wires at two lengths (about 1.5 and 3 um; snapped to whole
    context pitches) and per um = (C(L2) - C(L1)) / (L2 - L1), so wire ends cancel (as in Captable_Gen.py)
  - the SPEF gets per um x the wire's own length; ground = self - couplings to the other pattern wires
Resistance-only patterns (R6_...) are not solved: their values are copied from the template SPEF.

    python3 Rcx_Fc_Study.py --def patterns.def --list                       # what will be solved
    python3 Rcx_Fc_Study.py --def patterns.def --jobs 8                     # solve (resumable)
    python3 Rcx_Fc_Study.py --def patterns.def --limit 20 --jobs 2          # time a few
    python3 Rcx_Fc_Study.py --def patterns.def --write-spef patterns_default.spef patterns_fc.spef
         (template = OpenRCX's own extraction of patterns.def with -coupling_threshold 0; only capacitances change)

Results: Rcx_Fc_Study.jsonl (one line per pattern and length).
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, os, re, sys, time, types
import concurrent.futures as cf
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import Captable_Gen as G

OUT = os.path.join(HERE, "Rcx_Fc_Study.jsonl")
LNOM = (1.5, 3.0)
CAP_FAMILIES = ("O6", "U6", "OU6", "DU6")          # R6 = resistance only


def read_def(path):
    """{pattern: {"main": [(net, layer, x1, y1, x2, y2)], "ctx": [...]}} for the capacitance families"""
    pats = defaultdict(lambda: {"main": [], "ctx": []})
    sec, cur = False, None
    rx = re.compile(r"ROUTED (\S+) \( (-?\d+) (-?\d+)(?: -?\d+)? \) \( (\S+) (\S+)(?: -?\d+)? \)")
    for line in open(path):
        if line.startswith("NETS"):
            sec = True; continue
        if not sec:
            continue
        if line.startswith("END NETS"):
            break
        m = re.match(r"\s*- (\S+)", line)
        if m:
            cur = m.group(1); continue
        m = rx.search(line)
        if not m:
            continue
        lay, x1, y1 = m.group(1), int(m.group(2)) / 1000, int(m.group(3)) / 1000
        x2 = x1 if m.group(4) == "*" else int(m.group(4)) / 1000
        y2 = y1 if m.group(5) == "*" else int(m.group(5)) / 1000
        base = re.sub(r"_cntxM\d+$", "", cur.rsplit("_", 1)[0])
        if base.split("_")[0] not in CAP_FAMILIES:
            continue
        pats[base]["ctx" if "_cntxM" in cur else "main"].append((cur, lay, x1, y1, x2, y2))
    return {k: v for k, v in pats.items() if v["main"]}


def box(seg):
    """path (default width, no extension) -> (x1, y1, x2, y2) rectangle"""
    _, lay, x1, y1, x2, y2 = seg
    h = G.LAYERS[lay]["w"] / 2
    if y1 == y2:
        return (min(x1, x2), y1 - h, max(x1, x2), y1 + h)
    return (x1 - h, min(y1, y2), x1 + h, max(y1, y2))


def geometry(pat):
    """pattern -> rotated so the pattern wires run along x; returns mains [(net, layer, rect)], ctx [(layer, rect)],
    the slice start x0 and the two lengths"""
    horiz = pat["main"][0][3] == pat["main"][0][5]
    rot = (lambda r: r) if horiz else (lambda r: (r[1], r[0], r[3], r[2]))
    mains = [(s[0], s[1], rot(box(s))) for s in pat["main"]]
    ctx = [(s[1], rot(box(s))) for s in pat["ctx"]]
    xs = max(r[0] for _, _, r in mains)
    xe = min(r[2] for _, _, r in mains)
    if ctx:
        # context = crossing wires along x at a pitch: start the slice midway between two, whole pitches long
        pitches = []
        for lay in {l for l, _ in ctx}:
            c = sorted({round((r[0] + r[2]) / 2, 4) for l, r in ctx if l == lay})
            d = np.diff(c)
            if len(d):
                pitches.append((float(np.median(d)), lay, c))
        p, lay, c = max(pitches)
        first = next(x for x in c if x >= xs + 1.0)
        x0 = first - p / 2
        Ls = tuple(max(1, round(L / p)) * p for L in LNOM)
        if Ls[1] <= Ls[0]:
            Ls = (Ls[0], Ls[0] + p)
    else:
        x0 = xs + 1.0
        Ls = LNOM
    if x0 + Ls[1] > xe - 1.0:
        raise ValueError(f"pattern wires too short for the slice ({xe - xs:.2f} um)")
    return mains, ctx, x0, Ls


def build(pat, L, mesh):
    mains, ctx, x0, _ = geometry(pat)
    x1, x2 = x0, x0 + L
    conds = {}
    ylo, yhi = 1e9, -1e9
    for i, (net, lay, r) in enumerate(mains):
        lz = G.LAYERS[lay]
        w = r[3] - r[1]
        m = min(mesh, min(w, lz["t"]) / 2)
        conds[f"W{i}"] = [([x1, r[1], lz["z"]], [x2, r[3], lz["z"] + lz["t"]], m)]
        ylo, yhi = min(ylo, r[1]), max(yhi, r[3])
    gnd = []
    for lay, r in ctx:
        a, b = max(r[0], x1), min(r[2], x2)
        if b - a < 1e-6:
            continue
        lz = G.LAYERS[lay]
        m = min(2 * mesh, min(b - a, lz["t"]) / 2)
        gnd.append(([a, r[1], lz["z"]], [b, r[3], lz["z"] + lz["t"]], m))
    X1, X2, Y1, Y2 = x1 - G.MARGIN, x2 + G.MARGIN, ylo - G.MARGIN, yhi + G.MARGIN
    zt = min(G.LAYERS[l]["z"] for _, l, _ in mains)
    h = zt - G.SUB_Z[1]
    gr = h + 0.2
    gnd += G.graded_slab((X1, Y1), (X2, Y2), *G.SUB_Z, (x1 - gr, ylo - gr, x2 + gr, yhi + gr),
                         max(2 * mesh, h / 3), max(8 * mesh, h))
    conds["GND"] = gnd
    window = ([X1, Y1, G.SUB_Z[0]], [X2, Y2, G.MEDIA[-1][2]])
    return window, conds, [n for n, _, _ in mains]


def settings(a):
    return types.SimpleNamespace(mesh=a.mesh, diel_mesh=a.diel_mesh, margin=a.margin, depth=a.depth, tol=a.tol,
                                 uniform=None)


def key(name, pat, L, a):
    blob = json.dumps([name, pat, round(L, 6), a.mesh, a.diel_mesh, a.margin, a.depth, a.tol, G.MEDIA, G.LAYERS,
                       G.SUB_Z, G.MARGIN], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def run_one(task):
    name, pat, L, a = task
    import Fc_Cap3d
    t0 = time.time()
    window, conds, nets = build(pat, L, a.mesh)
    p, _, nrect = Fc_Cap3d.build_geometry(window, G.MEDIA, conds, settings(a), name)
    C = np.array(p.solve()) * 1e-6 * 1e15
    fn = [n.split("%")[0] for n in p.conductors()]
    idx = [fn.index(f"W{i}") for i in range(len(nets))]
    self_ = {nets[i]: float(C[idx[i], idx[i]]) for i in range(len(nets))}
    cc = {f"{nets[i]}|{nets[j]}": float(-C[idx[i], idx[j]]) for i in range(len(nets)) for j in range(len(nets)) if i < j}
    return dict(pattern=name, L=L, key=key(name, pat, L, a), self=self_, cc=cc, rects=nrect, sec=time.time() - t0)


def load(path):
    res = {}
    if os.path.exists(path):
        for l in open(path):
            if l.strip():
                r = json.loads(l); res[r["key"]] = r
    return res


def per_um(pats, res, a):
    """{net: (gnd per um, {other: cc per um})} for every solved pattern"""
    out = {}
    for name, pat in pats.items():
        try:
            _, _, _, Ls = geometry(pat)
        except ValueError:
            continue
        r1, r2 = res.get(key(name, pat, Ls[0], a)), res.get(key(name, pat, Ls[1], a))
        if not (r1 and r2):
            continue
        dL = Ls[1] - Ls[0]
        cc = defaultdict(dict)
        for k in r2["cc"]:
            x, y = k.split("|")
            v = (r2["cc"][k] - r1["cc"][k]) / dL
            cc[x][y] = v; cc[y][x] = v
        for n in r2["self"]:
            s = (r2["self"][n] - r1["self"][n]) / dL
            out[n] = (s - sum(cc[n].values()), dict(cc[n]))
    return out


def write_spef(pats, res, a, src, dst):
    """copy OpenRCX's template SPEF, replacing the capacitances of every solved pattern wire"""
    pu = per_um(pats, res, a)
    length = {}
    for pat in pats.values():
        for s in pat["main"]:
            r = box(s)
            length[s[0]] = max(r[2] - r[0], r[3] - r[1])
    lines = open(src).read().split("\n")
    names, out, i, nrep = {}, [], 0, 0
    pf = 1e-3                                                     # fF -> pF (template *C_UNIT 1 PF)
    while i < len(lines):
        t = lines[i].split()
        if lines[i].startswith("*NAME_MAP"):
            out.append(lines[i]); i += 1
            while i < len(lines) and lines[i].startswith("*") and lines[i][1:2].isdigit():
                a_, b_ = lines[i].split(None, 1); names[a_] = b_.strip(); out.append(lines[i]); i += 1
            continue
        if t and t[0] == "*D_NET":
            net = names.get(t[1], t[1])
            block = [lines[i]]; i += 1
            while i < len(lines) and not lines[i].startswith("*END"):
                block.append(lines[i]); i += 1
            block.append(lines[i] if i < len(lines) else "*END"); i += 1
            if net not in pu:
                out += block; continue
            nrep += 1
            gnd, cc = pu[net]
            L = length[net]
            rev = {v: k for k, v in names.items()}
            ci = block.index("*CAP"); ri = next(k for k in range(ci, len(block)) if block[k].startswith(("*RES", "*END")))
            caps = [b.split() for b in block[ci + 1:ri]]
            gnodes = [c[1] for c in caps if len(c) == 3]
            new = []
            for g in gnodes:
                new.append((g, None, gnd * L / len(gnodes) * pf))
            for other, v in cc.items():
                new.append((f"{rev.get(net, net)}", rev.get(other, other), v * L * pf))
            tot = sum(c[2] for c in new)
            blk = [f"*D_NET {t[1]} {tot:.6g}"] + block[1:ci + 1]
            for k, (x, y, v) in enumerate(new, 1):
                blk.append(f"{k} {x} {y} {v:.6g}" if y else f"{k} {x} {v:.6g}")
            out += blk + block[ri:]
            continue
        out.append(lines[i]); i += 1
    open(dst, "w").write("\n".join(out))
    print(f"wrote {dst}: {nrep} pattern wires replaced ({len(pu)} solved)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--def", dest="deff", required=True, help="patterns.def from bench_wires")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default=None, help="regex on pattern names")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--write-spef", nargs=2, metavar=("TEMPLATE", "OUT"))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--mesh", type=float, default=0.08)
    ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args()
    if a.deff.endswith(".gz") and not os.path.exists(a.deff[:-3]):
        import gzip, shutil
        with gzip.open(a.deff, "rb") as fi, open(a.deff[:-3], "wb") as fo:
            shutil.copyfileobj(fi, fo)
    if a.deff.endswith(".gz"):
        a.deff = a.deff[:-3]
    pats = read_def(a.deff)
    if a.only:
        pats = {k: v for k, v in pats.items() if re.search(a.only, k)}
    if a.write_spef:
        write_spef(pats, load(a.out), a, *a.write_spef); sys.exit()
    names = sorted(pats)
    if a.limit:
        step = max(1, len(names) // a.limit)
        names = names[::step][:a.limit]
    tasks, bad = [], []
    done = load(a.out)
    for n in names:
        try:
            _, _, _, Ls = geometry(pats[n])
        except Exception as e:
            bad.append((n, str(e))); continue
        for L in Ls:
            if key(n, pats[n], L, a) not in done:
                tasks.append((n, pats[n], L, a))
    fam = defaultdict(int)
    for n in names:
        fam[n.split("_")[0]] += 1
    print(f"{len(names)} patterns ({dict(fam)}), {len(tasks)} solves to do, {len(bad)} skipped"
          + (f" (e.g. {bad[0]})" if bad else ""), flush=True)
    if a.list:
        for n in names[:20]:
            m, c, x0, Ls = geometry(pats[n])
            print(f"  {n}: {len(m)} wires, {len(c)} context wires, L {Ls[0]:.3f}/{Ls[1]:.3f}")
        sys.exit()
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        for k, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            with open(a.out, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(f"  [{k}/{len(tasks)}] {r['pattern']} L {r['L']:.3f}: {r['sec']:.0f} s  ({time.time() - t0:.0f} s)",
                  flush=True)