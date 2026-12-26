#!/usr/bin/env python3
"""pex against FastCap2 on windows cut out of a whole-chip DEF (written by SAM_PEX/Tools/Gds_To_Def.py).

Made for sparse layouts (Dec 26): a chip's own windows, not CapBench's.  Each window: every rectangle of the DEF
clipped to it, solved by FastCap2 (no mirror copies, substrate plate grown by 10 um, layered dielectric of the active
stack -- as Ground_Plate_Study.py) and by pex with --ground-mirror=off and each --variant's options.  FastCap2 results
are cached (Window_Vs_Fc.jsonl, keyed by the window's geometry), so new pex variants cost nothing.

    # windows by hand (x1,y1,x2,y2 in um; ';' between windows), or N windows centred on long signal wires
    python3 Validation/Window_Vs_Fc.py full.def --tech ../SAM_PEX/Tables/X/Tech_X.cfg --windows "600,0,612,14"
    python3 Validation/Window_Vs_Fc.py full.def --tech ... --auto 10 --size 12 --jobs 2
    # pex variants (name=options), compared on the same FastCap2 results
    python3 Validation/Window_Vs_Fc.py full.def --tech ... --auto 10 --variant base= --variant new="--far-env=on --skip-layer=on"

Prints per window and over all windows: each net's total (couplings + substrate) pex vs FastCap2 for every net that
is not supply (--edge um: also leave out nets near the window edge), split into nets of 1 fF and more (the long
routed wires the window is cut around) and smaller ones (pins, stubs), and per window its largest nets.  FastCap2 takes about 10 minutes and up to ~5 GB
per 12 x 14 um window: --jobs 2 on 16 GB.
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, os, random, re, statistics, subprocess, sys, time
import concurrent.futures as cf
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Window_Vs_Fc.jsonl")
G = 10000                      # Gds_To_Def grid (DEF units per um)
EDGE = 0.0                     # --edge: leave out nets with metal closer than this to the window edge (default: keep all;
                               # FastCap2 and pex see the same cut metal, and the long wires under test cross the edge)
SEG = re.compile(r"(?:\+ ROUTED|NEW) (\S+) (\d+) \( (-?[\d.]+) (-?[\d.]+) \) \( (-?[\d.]+) (-?[\d.]+) \)")
SUPPLY = re.compile(r"^(vdd|vss|gnd|vcc|vccd\d*|vssd\d*|vpwr|vgnd)$", re.I)


def read_rects(path):
    """{net: [(layer, x1, y1, x2, y2)]} in grid units, from the flush paths of a Gds_To_Def DEF"""
    rects, net = defaultdict(list), None
    with open(path) as f:
        for line in f:
            if line.startswith("   - "):
                net = line.split()[1]; continue
            m = SEG.search(line)
            if not m or net is None or m.group(2) == "0":
                continue
            lay, w = m.group(1), int(m.group(2))
            xa, ya, xb, yb = (float(m.group(k)) for k in range(3, 7))
            if ya == yb:
                rects[net].append((lay, min(xa, xb), ya - w / 2, max(xa, xb), ya + w / 2))
            else:
                rects[net].append((lay, xa - w / 2, min(ya, yb), xa + w / 2, max(ya, yb)))
    return rects


def clip(rects, win):
    X1, Y1, X2, Y2 = (v * G for v in win)
    out = defaultdict(list)
    for net, rs in rects.items():
        for lay, x1, y1, x2, y2 in rs:
            r = (max(x1, X1), max(y1, Y1), min(x2, X2), min(y2, Y2))
            if r[2] > r[0] and r[3] > r[1]:
                out[net].append((lay,) + r)
    return out


def auto_windows(rects, n, size, seed):
    """n windows of size x size um centred on long (>= 3 x size) signal wires above li1, spread over the chip"""
    rnd = random.Random(seed)
    cands = []
    for net, rs in rects.items():
        if SUPPLY.match(net) or "/" in net:
            continue
        for lay, x1, y1, x2, y2 in rs:
            if lay != "li1" and max(x2 - x1, y2 - y1) >= 3 * size * G:
                cands.append((lay, x1, y1, x2, y2))
    rnd.shuffle(cands)
    wins = []
    for lay, x1, y1, x2, y2 in cands:
        t = rnd.uniform(0.3, 0.7)
        cx, cy = ((x1 + (x2 - x1) * t) / G, (y1 + y2) / 2 / G) if x2 - x1 >= y2 - y1 else ((x1 + x2) / 2 / G, (y1 + (y2 - y1) * t) / G)
        w = (round(cx - size / 2, 3), round(cy - size / 2, 3), round(cx + size / 2, 3), round(cy + size / 2, 3))
        if all(abs(w[0] - v[0]) > size or abs(w[1] - v[1]) > size for v in wins):
            wins.append(w)
        if len(wins) == n:
            break
    return wins


def window_key(win, clipped):
    blob = json.dumps([win, sorted((n, sorted(rs)) for n, rs in clipped.items())], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def solve_fc(task):
    name, win, clipped, work = task
    import Gds_Vs_Fc as V, Stack, Ground_Plate_Study as GP
    os.makedirs(os.path.join(work, "cap3d"), exist_ok=True)
    um = {n: [(lay, x1 / G, y1 / G, x2 / G, y2 / G) for lay, x1, y1, x2, y2 in rs] for n, rs in clipped.items()}
    V.INSET = 0.0
    V.write_cap3d(os.path.join(work, "cap3d", name + ".cap3d"), um, win, Stack.ACTIVE)
    st = argparse.Namespace(dir=work, mesh=0.08, diel_mesh=0.3, margin=1.0, depth=None, tol=1e-3, uniform=None, mirror_mesh=None)
    t0 = time.time()
    r = GP.solve((name, 10.0, False, st))
    return dict(name=name, win=win, names=r["names"], C=r["C"], sec=time.time() - t0)


def run_pex(pex, tech, dfile, opts):
    sx = dfile[:-4] + "_" + hashlib.sha1(opts.encode()).hexdigest()[:8] + ".sampex"
    p = subprocess.run([pex, dfile, tech, sx, "--ground-mirror=off"] + opts.split(), capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"pex failed on {dfile}:\n{p.stderr[-600:]}")
    s = json.load(open(sx))
    names = [n["name"] for n in s["nets"]]
    tot = {n["name"]: n.get("ground_fF", 0.0) for n in s["nets"]}
    for c in s["coupling"]:
        v = c["side_fF"] + c["overlap_fF"]
        tot[names[c["a"]]] += v; tot[names[c["b"]]] += v
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("defpath"); ap.add_argument("--tech", required=True)
    ap.add_argument("--pex", default=os.path.join(os.path.dirname(_R), "SAM_PEX", "pex"))
    ap.add_argument("--windows", default=None); ap.add_argument("--auto", type=int, default=0)
    ap.add_argument("--size", type=float, default=12.0); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--variant", action="append", default=None, help="name=pex options (repeatable); default base=")
    ap.add_argument("--jobs", type=int, default=1); ap.add_argument("--out", default=OUT)
    ap.add_argument("--edge", type=float, default=EDGE, help="leave out nets with metal closer than this to the edge (um)")
    ap.add_argument("--top", type=int, default=4, help="per window, list this many of its largest nets")
    a = ap.parse_args()
    variants = [v.split("=", 1) for v in (a.variant or ["base="])]
    rects = read_rects(a.defpath)
    wins = [tuple(float(x) for x in w.split(",")) for w in a.windows.split(";")] if a.windows else []
    if a.auto:
        wins += auto_windows(rects, a.auto, a.size, a.seed)
    if not wins:
        sys.exit("give --windows or --auto N")
    work = os.path.join(os.path.dirname(os.path.abspath(a.defpath)), "Window_Vs_Fc")
    os.makedirs(work, exist_ok=True)
    done = {}
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                r = json.loads(line); done[r["key"]] = r
            except ValueError:
                pass
    import Gds_To_Def as T
    tasks, info = [], []
    for k, win in enumerate(wins):
        c = clip(rects, win)
        key = window_key(win, c)
        name = f"W{k}_{key[:6]}"
        S = T.Shapes(vias=False)
        for n, rs in c.items():
            for lay, *r in rs:
                S.add(n, lay, tuple(int(round(v)) for v in r))
        dfile = os.path.join(work, name + ".def")
        S.write(dfile, tuple(int(round(v * G)) for v in win), name)
        info.append((name, win, c, key, dfile))
        if key not in done:
            tasks.append((name, win, c, work))
    print(f"{len(wins)} windows, {len(tasks)} to solve with FastCap2, {a.jobs} at a time", flush=True)
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        futs = {ex.submit(solve_fc, t): t for t in tasks}
        for f in cf.as_completed(futs):
            r = f.result()
            key = [i[3] for i in info if i[0] == r["name"]][0]
            r["key"] = key
            with open(a.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            done[key] = r
            print(f"  FastCap2 {r['name']} {r['win']}: {r['sec']:.0f} s", flush=True)
    allrows = defaultdict(list)
    for name, win, c, key, dfile in info:
        r = done[key]
        N, C = r["names"], r["C"]
        X1, Y1, X2, Y2 = (v * G for v in win)
        E = a.edge * G
        inner = [n for n in N if n != "GROUND" and not SUPPLY.match(n) and n in c and
                 all(x1 - X1 >= E and y1 - Y1 >= E and X2 - x2 >= E and Y2 - y2 >= E for _, x1, y1, x2, y2 in c[n])]
        inner = [n for n in inner if C[N.index(n)][N.index(n)] > 0.05]
        tots = {vname: run_pex(a.pex, a.tech, dfile, opts) for vname, opts in variants}
        print(f"{name} {win}: {len(inner)} nets")
        for n in inner:
            fc = C[N.index(n)][N.index(n)]
            for vname in tots:
                allrows[vname].append((n, fc, tots[vname].get(n, 0.0)))
        for n in sorted(inner, key=lambda n: -C[N.index(n)][N.index(n)])[:a.top]:
            fc = C[N.index(n)][N.index(n)]
            print(f"    {n:<26} FastCap2 {fc:7.3f} fF  " +
                  "  ".join(f"{v} {(tots[v].get(n, 0.0) - fc) / fc * 100:+5.0f}%" for v in tots))
    for label, keep in (("nets >= 1 fF (long wires)", lambda f: f >= 1.0), ("nets < 1 fF (pins, stubs)", lambda f: f < 1.0)):
        print(f"\nall windows, {label}:")
        for vname, rows in allrows.items():
            rs = [r for r in rows if keep(r[1])]
            errs = [(p - f) / f * 100 for _, f, p in rs]
            if errs:
                print(f"  {vname:<10} n={len(errs):4d}  mean |err| {statistics.mean(abs(e) for e in errs):5.1f}%  median "
                      f"{statistics.median(abs(e) for e in errs):5.1f}%  signed {statistics.mean(errs):+5.1f}%  "
                      f"sum pex/FC {sum(p for _, _, p in rs) / sum(f for _, f, _ in rs):.3f}")


if __name__ == "__main__":
    main()