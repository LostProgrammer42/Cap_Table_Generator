#!/usr/bin/env python3
"""Cut-out study (new; changes no older group or table): why are clean real crossings ~1.5x too high in pex?

Picks real crossings from a kept CapBench run and solves each one in FastCap2 in five steps, from the real window
down to the table's own geometry.  pex is run on exactly the same geometry at every step.  Where pex and FastCap2
stop agreeing is where the cause sits.

    cd /home/stavan/PEX_Tool/Cap_Table_Generator
    python3 Cutout_Study.py --run /home/stavan/PEX_Tool/SAM_PEX/Runs/Cb_Diag --dir /home/stavan/PEX_Tool/Capbench/small \\
        --pick-only                       # list the crossings it would solve (fast, no FastCap2)
    python3 Cutout_Study.py --run /home/stavan/PEX_Tool/SAM_PEX/Runs/Cb_Diag --dir /home/stavan/PEX_Tool/Capbench/small \\
        --n 20 --jobs 8                   # solve (resumable: finished solves are kept in Cutout_Study.jsonl)
    python3 Cutout_Study.py --summary     # print the results again

Which crossings (the cleanest ones, where the diagnosis still shows ~1.5x):
  - the net pair has no sidewall coupling in pex and exactly one inter-layer shape pair: this crossing
  - a real "through" crossing: following the metal, both wires run on >= --min-arm um past it on both sides
  - the crossing area is >= --min-edge um from the window edge; RWCap coupling >= 0.005 fF
  - spread over the layer pairs (li1-met1, met1-met2, met2-met3), and over windows

The five steps (all with the CapBench layered dielectric and substrate; the same stack the tables were built on):
  S0 full window   the CAP3D window exactly as RWCap solved it (every net, vias, every layer)
  S1 two layers    only the metal on the crossing's two layers (every net); no vias, no other layers
  S2 two nets      only the two crossing nets' metal on those two layers (no neighbours)
  S3 real arms     two straight wires only (each wire's run through the crossing, metal followed as in
                   diag_interlayer.py), real widths and real arm lengths, built the way the table builds a case
  S4 table case    the same two wires with the table's 4 um arms (8 um wires centred on the crossing, no
                   neighbours): exactly the table's all-sides-open case
What each step change tells:
  S0 -> S1  other layers and vias (pex ignores them for this pair)
  S1 -> S2  the same-layer neighbours (pex models these with the side factors)
  S2 -> S3  the nets' other metal on these layers (pads, branches)
  S3 -> S4  arm length (pex has no arm length: it always uses the table's 4 um)
  S4        pex vs FastCap2 here checks the table and its lookup on its own geometry
  FastCap2 S0 vs RWCap: does our solver agree with RWCap on this pair (study 5 said ~1% away from the edge)

FastCap2 settings as the tables: mesh 0.08 um, crossing wires' panels <= half their width / thickness, dielectric
mesh 0.3 um.  pex: <pex-dir>/pex with <pex-dir>/Tables/Tech_Capbench.cfg, inter-layer table on.
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, collections, glob, hashlib, json, math, os, re, statistics, subprocess, sys, tempfile, time, types
import concurrent.futures as cf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "Cutout_Study.jsonl")
STEPS = ("S0", "S1", "S2", "S3", "S4")
STEP_NAME = {"S0": "full window", "S1": "two layers", "S2": "two nets", "S3": "real arms", "S4": "table case"}
X_ARM = 4.0          # Interlayer_Gen.py X_L = 8 um: crossing wires run 4 um past the centre on each side
VERSION = 1          # part of every result key: change only if a step's geometry changes


# ------------------------------------------------------------------ helpers shared with diag_interlayer.py
def build_index(segs, cell=0.5):
    idx = collections.defaultdict(list)
    for i, t in enumerate(segs):
        x1, y1, x2, y2 = t["llx"], t["lly"], t["llx"] + t["wx"], t["lly"] + t["wy"]
        for gx in range(int(x1 // cell), int(x2 // cell) + 1):
            for gy in range(int(y1 // cell), int(y2 // cell) + 1):
                idx[(t["layer"], gx, gy)].append(i)
    return idx, cell


def arm(segs, index, w, start, sign, cap=10.0):
    """how far wire w's net runs on past `start` in direction `sign`, following same-net same-layer metal along
    the wire's centre line (as diag_interlayer.py, without its 4 um cap)"""
    idx, cell = index
    H = w["dir"] == "H"
    c = (w["lly"] + 0.5 * w["wy"]) if H else (w["llx"] + 0.5 * w["wx"])
    end = start
    while abs(end - start) < cap:
        p = end + sign * 1e-6
        x, y = (p, c) if H else (c, p)
        best = None
        for i in idx.get((w["layer"], int(x // cell), int(y // cell)), ()):
            t = segs[i]
            if t["net"] != w["net"]:
                continue
            tx1, ty1, tx2, ty2 = t["llx"], t["lly"], t["llx"] + t["wx"], t["lly"] + t["wy"]
            if not (tx1 <= x <= tx2 and ty1 <= y <= ty2):
                continue
            far = (tx2 if sign > 0 else tx1) if H else (ty2 if sign > 0 else ty1)
            if best is None or sign * far > sign * best:
                best = far
        if best is None or sign * (best - end) <= 1e-9:
            break
        end = best
    return round(min(cap, abs(end - start)), 9)


# ------------------------------------------------------------------ picking the crossings
def pick(a):
    sys.path.insert(0, a.pex_dir)
    import Spef_Lite
    cands = []
    for sx in sorted(glob.glob(os.path.join(a.run, "work", "*.sampex"))):
        w = os.path.splitext(os.path.basename(sx))[0]
        lab = os.path.join(a.dir, "labels_rwcap", w + ".spef")
        if not os.path.exists(lab) or not os.path.exists(os.path.join(a.dir, "cap3d", w + ".cap3d")):
            continue
        s = json.load(open(sx))
        names, segs, layers = [n["name"] for n in s["nets"]], s["segments"], s["layers"]
        _, rc = Spef_Lite.read(lab)
        per = collections.defaultdict(list)
        for p in s["pairs"]:
            if p["fF"] <= 0:
                continue
            sa, sb = segs[p["a"]], segs[p["b"]]
            per[tuple(sorted((names[sa["net"]], names[sb["net"]])))].append(p)
        index = None
        for key, ps in per.items():
            if len(ps) != 1 or ps[0]["type"] == "side":
                continue
            p = ps[0]
            sa, sb = segs[p["a"]], segs[p["b"]]
            if abs(sa["layer"] - sb["layer"]) != 1 or sa["via"] or sb["via"] or sa["dir"] == sb["dir"]:
                continue
            if "N" in (sa["dir"], sb["dir"]):
                continue
            rw = rc.get(key, 0.0) * 1e3
            if rw < 0.005:
                continue
            lo, hi = (sa, sb) if sa["layer"] < sb["layer"] else (sb, sa)
            rect = (max(lo["llx"], hi["llx"]), max(lo["lly"], hi["lly"]),
                    min(lo["llx"] + lo["wx"], hi["llx"] + hi["wx"]), min(lo["lly"] + lo["wy"], hi["lly"] + hi["wy"]))
            dx1, dy1, dx2, dy2 = s["die"]
            edge = min(rect[0] - dx1, dx2 - rect[2], rect[1] - dy1, dy2 - rect[3])
            if edge < a.min_edge:
                continue
            if index is None:
                index = build_index(segs)
            arms = {}
            for tag, wseg in (("A", lo), ("B", hi)):
                if wseg["dir"] == "H":
                    arms[tag] = (arm(segs, index, wseg, rect[0], -1), arm(segs, index, wseg, rect[2], 1))
                else:
                    arms[tag] = (arm(segs, index, wseg, rect[1], -1), arm(segs, index, wseg, rect[3], 1))
            if min(arms["A"] + arms["B"]) < a.min_arm:
                continue
            width = lambda t: t["wy"] if t["dir"] == "H" else t["wx"]
            cands.append(dict(window=w, netA=names[lo["net"]], netB=names[hi["net"]],
                              layA=layers[lo["layer"]], layB=layers[hi["layer"]],
                              dirA=lo["dir"], dirB=hi["dir"], wA=round(width(lo), 6), wB=round(width(hi), 6),
                              rect=[round(v, 6) for v in rect], armsA=arms["A"], armsB=arms["B"],
                              edge=round(edge, 4), pex_run=p["fF"], rwcap=rw))
    # spread: round robin over layer pairs, one crossing per window first
    by_lp = collections.defaultdict(list)
    for c in cands:
        by_lp[c["layA"] + "-" + c["layB"]].append(c)
    for lp in by_lp:
        h = lambda c: hashlib.md5((c["window"] + c["netA"] + c["netB"]).encode()).hexdigest()
        by_lp[lp].sort(key=h)                   # fixed, but not biased towards the first windows by name
    chosen, used = [], set()
    lps = sorted(by_lp)
    while len(chosen) < a.n and any(by_lp.values()):
        for lp in lps:
            q = by_lp[lp]
            if not q or len(chosen) >= a.n:
                continue
            k = next((i for i, c in enumerate(q) if c["window"] not in used), 0)   # a new window if there is one
            c = q.pop(k)
            chosen.append(c); used.add(c["window"])
    return chosen, len(cands)


# ------------------------------------------------------------------ geometry of each step
def load_cap3d(a, w):
    import Cap3d_To_Def, Fc_Cap3d as F
    path = os.path.join(a.dir, "cap3d", w + ".cap3d")
    layers, win, conds = Cap3d_To_Def.parse(path)
    _, media, _ = F.parse_cap3d(path)
    blocks = []                                   # (net, layer name, layer type, x1, y1, x2, y2, z, t)
    for name, bl in conds:
        for L, x1, y1, x2, y2, z, t in bl:
            ln, lt = layers.get(L, ("?", "?"))
            blocks.append((name, ln, lt, x1, y1, x2, y2, z, t))
    return win, media, blocks


def fine(c, lay_t, w, mesh):
    return min(mesh, w / 2, lay_t / 2)


def step_geometry(a, c, step):
    """-> (window ((x1,y1,z1),(x2,y2,z2)), media, conductors {name: [(lo, hi, md)]}, pex shapes
    [(net, layer, x1, y1, x2, y2)], die (x1, y1, x2, y2), names of the two nets)"""
    import Captable_Gen as G, Interlayer_Study as IS
    if step in ("S0", "S1", "S2"):
        win, media, blocks = load_cap3d(a, c["window"])
        conds, shapes = collections.defaultdict(list), []
        for net, ln, lt, x1, y1, x2, y2, z, t in blocks:
            keep = (step == "S0" or net == "GROUND" or
                    (step == "S1" and lt == "interconnect" and ln in (c["layA"], c["layB"])) or
                    (step == "S2" and lt == "interconnect" and
                     ((net == c["netA"] and ln == c["layA"]) or (net == c["netB"] and ln == c["layB"]))))
            if not keep:
                continue
            md = None
            if net in (c["netA"], c["netB"]) and lt == "interconnect":
                md = fine(c, t, min(x2 - x1, y2 - y1), a.mesh)
            conds[net].append(([x1, y1, z], [x2, y2, z + t], md) if md else ([x1, y1, z], [x2, y2, z + t]))
            if net != "GROUND" and lt == "interconnect" and ln in G.LAYERS:
                shapes.append((net, ln, x1, y1, x2, y2))
        die = (win[0][0], win[0][1], win[1][0], win[1][1])
        return (win[0], win[1]), media, dict(conds), shapes, die, (c["netA"], c["netB"])
    # S3 / S4: the table's own builder (Interlayer_Study.build: A along x, B along y, crossing at the origin,
    # graded substrate, 2 um margin), then the wires are cut to the real arms for S3
    case = dict(kind="cross", lo=c["layA"], hi=c["layB"], wA=c["wA"], wB=c["wB"])
    win, conds = IS.build(case, 2 * X_ARM, a.mesh)
    if step == "S3":
        (lo3, hi3, md), = conds["A"]
        conds["A"] = [([-c["wB"] / 2 - c["armsA"][0], lo3[1], lo3[2]], [c["wB"] / 2 + c["armsA"][1], hi3[1], hi3[2]], md)]
        (lo3, hi3, md), = conds["B"]
        conds["B"] = [([lo3[0], -c["wA"] / 2 - c["armsB"][0], lo3[2]], [hi3[0], c["wA"] / 2 + c["armsB"][1], hi3[2]], md)]
    shapes = []
    for net, lay in (("A", c["layA"]), ("B", c["layB"])):
        (lo3, hi3, _), = conds[net]
        shapes.append((net, lay, lo3[0], lo3[1], hi3[0], hi3[1]))
    die = (win[0][0], win[0][1], win[1][0], win[1][1])
    return win, G.MEDIA, conds, shapes, die, ("A", "B")


def width_ok(c):
    """S3 / S4 put the crossing area at the origin with A along x: its x extent must be B's width (true when the
    wires fully cross).  Checked from the real crossing rectangle."""
    rx = c["rect"][2] - c["rect"][0]; ry = c["rect"][3] - c["rect"][1]
    along_A = rx if c["dirA"] == "H" else ry
    return abs(along_A - c["wB"]) < 1e-3


# ------------------------------------------------------------------ pex on a set of shapes
def write_def(path, shapes, die):
    DBU, OFF = 10000, 20.0           # shifted by 20 um so no coordinate is negative (as Pex_Vs_Fc.py)
    i = lambda v: int(round((v + OFF) * DBU))
    iw = lambda v: int(round(v * DBU))
    nets = collections.defaultdict(list)
    for net, ln, x1, y1, x2, y2 in shapes:
        dx, dy = x2 - x1, y2 - y1
        if dx <= 0 or dy <= 0:
            continue
        if dx >= dy:
            yc = (y1 + y2) / 2
            nets[net].append(f"{ln} {iw(dy)} ( {i(x1)} {i(yc)} ) ( {i(x2)} {i(yc)} )")
        else:
            xc = (x1 + x2) / 2
            nets[net].append(f"{ln} {iw(dx)} ( {i(xc)} {i(y1)} ) ( {i(xc)} {i(y2)} )")
    with open(path, "w") as f:
        f.write(f"VERSION 5.7 ;\nDIVIDERCHAR \"/\" ;\nBUSBITCHARS \"[]\" ;\nDESIGN CUT ;\nUNITS DISTANCE MICRONS {DBU} ;\n"
                f"DIEAREA ( {i(die[0])} {i(die[1])} ) ( {i(die[2])} {i(die[3])} ) ;\n\nSPECIALNETS {len(nets)} ;\n")
        for name, segs in nets.items():
            f.write(f"   - {name}\n      + ROUTED " + "\n      NEW ".join(segs) + " ;\n")
        f.write("END SPECIALNETS\n\nEND DESIGN\n")


def run_pex(a, shapes, die, pair):
    with tempfile.TemporaryDirectory(prefix="cut_") as tmp:
        df, sx = os.path.join(tmp, "c.def"), os.path.join(tmp, "c.sampex")
        write_def(df, shapes, die)
        cmd = [os.path.join(a.pex_dir, "pex"), df, os.path.join(a.pex_dir, a.tech), sx,
               f"--cap-env={a.cap_env}", "--interlayer=on"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not os.path.exists(sx):
            raise RuntimeError("pex failed: " + (p.stderr or p.stdout)[-300:])
        s = json.load(open(sx))
    names = [n["name"] for n in s["nets"]]
    side = ov = 0.0
    for cc in s["coupling"]:
        if {names[cc["a"]], names[cc["b"]]} == set(pair):
            side += cc["side_fF"]; ov += cc["overlap_fF"]
    return side + ov, side


# ------------------------------------------------------------------ one solve
def rkey(c, step, a):
    blob = json.dumps([VERSION, c["window"], c["netA"], c["netB"], c["rect"], step, a.mesh, a.diel_mesh, a.tech,
                       a.cap_env], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def solve(task):
    c, step, a = task
    import numpy as np, Fc_Cap3d as F
    win, media, conds, shapes, die, pair = step_geometry(a, c, step)
    t0 = time.time()
    pex_v, pex_side = run_pex(a, shapes, die, pair)
    st = types.SimpleNamespace(mesh=a.mesh, diel_mesh=a.diel_mesh, margin=1.0, depth=None, tol=1e-3, uniform=None)
    p, _, _ = F.build_geometry(win, media, conds, st, f"{c['window']}-{step}")
    C = np.array(p.solve()) * 1e9               # um geometry -> fF (as Interlayer_Gen.py)
    n = [x.split("%")[0] for x in p.conductors()]
    fc = float(-C[n.index(pair[0].replace("%", "_")), n.index(pair[1].replace("%", "_"))])
    return dict(key=rkey(c, step, a), cross=c, step=step, fc=fc, pex=pex_v, pex_side=pex_side,
                nconds=len(conds), sec=time.time() - t0)


# ------------------------------------------------------------------ report
def report(rows):
    by = collections.defaultdict(dict)
    for r in rows:
        c = r["cross"]
        by[(c["window"], c["netA"], c["netB"])][r["step"]] = r
    print(f"{len(by)} crossings.  fF.  'pex/FC' = pex / FastCap2 on the same geometry.\n")
    hdr = f"{'window':8s} {'layers':10s} {'wA':>5s} {'wB':>5s} {'arms A':>11s} {'arms B':>11s} {'edge':>5s} {'RWCap':>7s}"
    print(hdr + "".join(f" {s + ' FC':>8s} {s + ' pex':>8s}" for s in STEPS))
    ratios = collections.defaultdict(list)
    for k, st in sorted(by.items()):
        c = next(iter(st.values()))["cross"]
        line = (f"{c['window']:8s} {c['layA'] + '-' + c['layB']:10s} {c['wA']:5.2f} {c['wB']:5.2f} "
                f"{c['armsA'][0]:5.2f}/{c['armsA'][1]:<5.2f} {c['armsB'][0]:5.2f}/{c['armsB'][1]:<5.2f} "
                f"{c['edge']:5.2f} {c['rwcap']:7.4f}")
        for s in STEPS:
            r = st.get(s)
            line += f" {r['fc']:8.4f} {r['pex']:8.4f}" if r else f" {'-':>8s} {'-':>8s}"
        print(line)
        g = lambda s, f: st[s][f] if s in st else None
        if g("S0", "fc"):
            ratios["FastCap2 S0 / RWCap"].append(g("S0", "fc") / c["rwcap"])
            ratios["pex S0 / RWCap"].append(g("S0", "pex") / c["rwcap"])
        for s in STEPS:
            if s in st and st[s]["fc"] > 0:
                ratios[f"pex/FC  {s} {STEP_NAME[s]}"].append(st[s]["pex"] / st[s]["fc"])
        for s1, s2 in zip(STEPS, STEPS[1:]):
            if s1 in st and s2 in st and st[s1]["fc"] > 0 and st[s1]["pex"] > 0:
                ratios[f"FC  {s2}/{s1}"].append(st[s2]["fc"] / st[s1]["fc"])
                ratios[f"pex {s2}/{s1}"].append(st[s2]["pex"] / st[s1]["pex"])
    print("\nmedians (n, median, min, max):")
    for name, v in ratios.items():
        v = sorted(v)
        print(f"   {name:28s} n={len(v):3d}  median {statistics.median(v):6.3f}   min {v[0]:6.3f}   max {v[-1]:6.3f}")
    print("\nReading it: 'pex/FC' should be ~1 at S4 (table geometry).  The first step going down from S4 to S0 where it"
          "\nmoves away from 1 is the effect pex gets wrong.  'FC Sx/Sy' is how much that step really changes the coupling;"
          "\n'pex Sx/Sy' is how much pex thinks it changes.")


def load(path):
    rows = {}
    if os.path.exists(path):
        for l in open(path):
            if l.strip():
                r = json.loads(l); rows[r["key"]] = r
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="Run_Capbench.py output folder made with --keep (e.g. SAM_PEX/Runs/Cb_Diag)")
    ap.add_argument("--dir", help="CapBench split folder (cap3d/, labels_rwcap/)")
    ap.add_argument("--pex-dir", default="/home/stavan/PEX_Tool/SAM_PEX", help="folder with pex, the tech file, "
                    "Cap3d_To_Def.py and Spef_Lite.py")
    ap.add_argument("--tech", default="Tables/Tech_Capbench.cfg", help="tech file inside --pex-dir")
    ap.add_argument("--cap-env", default="off", choices=("on", "off"), help="as Run_Capbench.py (default off)")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--min-arm", type=float, default=1.0)
    ap.add_argument("--min-edge", type=float, default=1.5)
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--mesh", type=float, default=0.08)
    ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--pick-only", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    a.pex_dir = os.path.abspath(a.pex_dir)
    sys.path.insert(0, a.pex_dir)
    if a.summary:
        report(list(load(a.out).values())); sys.exit()
    if not a.run or not a.dir:
        ap.error("--run and --dir are needed (or --summary)")
    chosen, ncand = pick(a)
    bad = [c for c in chosen if not width_ok(c)]
    chosen = [c for c in chosen if width_ok(c)]
    print(f"{ncand} crossings pass the filters; solving {len(chosen)}"
          + (f" ({len(bad)} dropped: the wires only partly cross)" if bad else ""))
    for c in chosen:
        print(f"   {c['window']:8s} {c['netA']} ({c['layA']}, w {c['wA']:.3f}, arms {c['armsA'][0]:.2f}/{c['armsA'][1]:.2f})"
              f" x {c['netB']} ({c['layB']}, w {c['wB']:.3f}, arms {c['armsB'][0]:.2f}/{c['armsB'][1]:.2f})"
              f"  edge {c['edge']:.2f}  pex {c['pex_run']:.4f}  RWCap {c['rwcap']:.4f}")
    if a.pick_only:
        sys.exit()
    done = load(a.out)
    steps = [s for s in a.steps.split(",") if s]
    tasks = [(c, s, a) for c in chosen for s in steps if rkey(c, s, a) not in done]
    tasks.sort(key=lambda t: t[1] not in ("S0", "S1"))        # the big solves first
    print(f"{len(tasks)} solves to do ({len(chosen) * len(steps) - len(tasks)} already in {a.out}), {a.jobs} at a time",
          flush=True)
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        futs = {ex.submit(solve, t): t for t in tasks}
        for f in cf.as_completed(futs):
            c, s, _ = futs[f]
            try:
                r = f.result()
            except Exception as e:
                print(f"   FAILED {c['window']} {c['netA']} x {c['netB']} {s}: {e}", flush=True); continue
            with open(a.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            done[r["key"]] = r
            print(f"   {c['window']:8s} {s} {STEP_NAME[s]:12s} FC {r['fc']:.4f}  pex {r['pex']:.4f}  ({r['sec']:.0f} s)",
                  flush=True)
    keys = {rkey(c, s, a) for c in chosen for s in steps}
    report([r for k, r in done.items() if k in keys])