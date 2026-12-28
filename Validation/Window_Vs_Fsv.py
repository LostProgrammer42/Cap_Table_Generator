#!/usr/bin/env python3
"""pex against OpenROAD's field solver (fsv), net by net, on a routed chip -- the check OpenROAD's own pex is scored
with (compare_pex_fsv), so the two extractors can be put side by side.

For each sampled signal net: its window is the net's bounding box grown by --halo; every rectangle of the DEF
within the window plus --margin is clipped there (OpenROAD's readNetWindow does the same), the supply nets are
grounded, and fsv solves the net's row on the ITF stack.  pex's numbers come from its SPEF of the same DEF (run pex
on the whole chip once).  The heights of the layers come from the active stack (SAMPEX_STACK): use the stack made
from the same ITF (Solver_Setup/Itf_To_Stack.py), or the two tools see different chips -- checked at start.

    python3 Validation/Window_Vs_Fsv.py full.def --spef pex.spef --itf sky130.itf --fsv ./fsv_run \\
            --stack Stacks/Stack_Sky130.cfg --sample 200 --halo 10 --tol 0.003 --jobs 4 --threads 4

Reported (as in OpenROAD's pex README): totals within 5%, within 5% or 0.1 fF, median and 90th percentile of the
total's error, and signal couplings above 5% of the net's total that are within 20% (or 0.1 fF).
Differences from compare_pex_fsv, on purpose: the net is the metal pex extracted (the DEF's rectangles, cell pin
shapes included as the DEF has them), not OpenROAD's routing with the pins as a separate conductor; vias are not
in the DEF (the window checks before this one leave them out the same way).
fsv results are cached in --out (Window_Vs_Fsv.jsonl), keyed by the net's window geometry and the solve settings.
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Validation")] + \
    [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, os, random, re, statistics, subprocess, sys, tempfile, time
import concurrent.futures as cf
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Window_Vs_Fsv.jsonl")
CELL = 20.0                                   # spatial index cell, um


# ------------------------------------------------------------------ inputs
def read_spef(path):
    """{net: (total fF, {other net: coupling fF})} from a SPEF (names unescaped)"""
    nm, out = {}, {}
    unesc = lambda s: re.sub(r"\\(.)", r"\1", s)
    cur = None; cap = False
    with open(path) as f:
        for line in f:
            if line.startswith("*NAME_MAP"):
                for l2 in f:
                    p = l2.split()
                    if not p:
                        if nm: break
                        continue
                    if not p[0].startswith("*") or len(p) != 2:
                        break
                    nm[p[0]] = unesc(p[1])
                continue
            if line.startswith("*D_NET"):
                p = line.split()
                cur = unesc(nm.get(p[1], p[1])); out[cur] = [float(p[2]) * 1e3, defaultdict(float)]; cap = False
            elif line.startswith("*CAP"):
                cap = True
            elif line.startswith("*RES") or line.startswith("*END"):
                cap = False
            elif cap and cur is not None:
                p = line.split()
                if len(p) == 4:                      # k node node value: a coupling
                    a, b = p[1].split(":")[0], p[2].split(":")[0]
                    na, nb = unesc(nm.get(a, a)), unesc(nm.get(b, b))
                    other = nb if na == cur else na
                    out[cur][1][other] += float(p[3]) * 1e3
    return {k: (v[0], dict(v[1])) for k, v in out.items()}


def supply_nets(pins_path, names):
    sup = set()
    if pins_path and os.path.exists(pins_path):
        for line in open(pins_path):
            p = line.split()
            if len(p) == 2 and p[0] == "SUPPLY":
                sup.add(p[1])
    import Window_Vs_Fc as W
    sup |= {n for n in names if W.SUPPLY.match(n)}
    return sup


def check_heights(stack, itf, fsv):
    """the stack's layer heights against the ITF as Itf_To_Stack places it (what fsv sees)"""
    import Itf_To_Stack as I
    blocks, _ = I.read_itf(itf)
    _, cond, _ = I.place(blocks)
    bad = []
    for n, L in stack.LAYERS.items():
        c = cond.get(n)
        if c is None or abs(c["z0"] - L["z"]) > 1e-3 or abs(c["z1"] - (L["z"] + L["t"])) > 1e-3:
            bad.append(n)
    if bad:
        sys.exit(f"the stack ({stack.path}) and {itf} place {', '.join(bad)} differently: make the stack from the "
                 f"ITF with Solver_Setup/Itf_To_Stack.py and pass it with --stack")


class Index:
    def __init__(self, rects):
        self.g = defaultdict(list)
        for net, rs in rects.items():
            for lay, x1, y1, x2, y2 in rs:
                for cx in range(int(x1 // CELL), int(x2 // CELL) + 1):
                    for cy in range(int(y1 // CELL), int(y2 // CELL) + 1):
                        self.g[(cx, cy)].append((net, lay, x1, y1, x2, y2))

    def query(self, X1, Y1, X2, Y2):
        seen, out = set(), []
        for cx in range(int(X1 // CELL), int(X2 // CELL) + 1):
            for cy in range(int(Y1 // CELL), int(Y2 // CELL) + 1):
                for r in self.g.get((cx, cy), ()):
                    if r in seen:
                        continue
                    seen.add(r)
                    net, lay, x1, y1, x2, y2 = r
                    a, b, c, d = max(x1, X1), max(y1, Y1), min(x2, X2), min(y2, Y2)
                    if c > a and d > b:
                        out.append((net, lay, a, b, c, d))
        return out


# ------------------------------------------------------------------ one net
def window_of(net, rects, idx, halo, margin):
    rs = rects[net]
    bx = (min(r[1] for r in rs), min(r[2] for r in rs), max(r[3] for r in rs), max(r[4] for r in rs))
    win = (bx[0] - halo, bx[1] - halo, bx[2] + halo, bx[3] + halo)
    clip = (win[0] - margin, win[1] - margin, win[2] + margin, win[3] + margin)
    return win, idx.query(*clip)


def solve(task):
    net, win, shapes, supply, layers, a = task
    t0 = time.time()
    by = defaultdict(list)
    for n, lay, x1, y1, x2, y2 in shapes:
        if lay in layers:
            z0, z1 = layers[lay]
            by[n].append(f"box {x1:.4f} {y1:.4f} {z0:.4f} {x2:.4f} {y2:.4f} {z1:.4f}")
    L = [f"window {win[0]:.4f} {win[1]:.4f} {win[2]:.4f} {win[3]:.4f}", f"solve {net}"]
    for n, bl in by.items():
        L.append(f"net {n}" + (" ground" if n in supply else ""))
        L += bl
    with tempfile.NamedTemporaryFile("w", suffix=".g", delete=False) as f:
        f.write("\n".join(L) + "\n"); gpath = f.name
    try:
        p = subprocess.run([a.fsv, a.itf, gpath, str(a.tol), str(a.threads)], capture_output=True, text=True,
                           timeout=a.timeout or None)
    except subprocess.TimeoutExpired:
        return dict(net=net, error=f"no answer within --timeout {a.timeout:g} s ({sum(len(v) for v in by.values())} boxes)")
    finally:
        os.unlink(gpath)
    row = [l for l in p.stdout.splitlines() if l.startswith("ROW ")]
    if p.returncode != 0 or not row:
        return dict(net=net, error=(p.stderr or p.stdout)[-400:])
    t = row[0].split()
    total, sigma = float(t[3]), float(t[5])
    coup = {}
    for m in re.finditer(r"C\((\S+?)\) (\S+)", row[0]):
        if m.group(1) not in supply:
            coup[m.group(1)] = float(m.group(2))
    return dict(net=net, total=total, sigma=sigma, coup=coup, boxes=sum(len(v) for v in by.values()),
                sec=time.time() - t0)


def key_of(net, win, shapes, a):
    blob = json.dumps([net, [round(v, 4) for v in win], sorted(shapes), a.tol, os.path.basename(a.itf)])
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


# ------------------------------------------------------------------ report
def report(rows, spef):
    errs, absf, cpl = [], [], []
    print(f"\n{'net':<32}{'pex fF':>10}{'fsv fF':>10}{'err':>8}")
    for r in sorted(rows, key=lambda r: -r["total"]):
        if r["net"] not in spef:
            continue
        pt, pc = spef[r["net"]]
        e = pt / r["total"] - 1
        errs.append(e); absf.append(abs(pt - r["total"]))
        print(f"{r['net'][:31]:<32}{pt:10.4f}{r['total']:10.4f}{100 * e:+7.1f}%")
        for o, v in r["coup"].items():
            if v >= 0.05 * r["total"]:
                p = pc.get(o, 0.0)
                cpl.append((abs(p / v - 1) <= 0.20, abs(p - v) <= 0.1))
    n = len(errs)
    if not n:
        print("no nets to compare"); return
    ab = sorted(abs(e) for e in errs)
    w5 = sum(abs(e) <= 0.05 for e in errs) / n
    w5f = sum(abs(e) <= 0.05 or d <= 0.1 for e, d in zip(errs, absf)) / n
    print(f"\n{n} nets (pex vs fsv):")
    print(f"  totals within 5% or 0.1 fF       {100 * w5f:5.1f}%")
    print(f"  totals within 5%                 {100 * w5:5.1f}%")
    print(f"  total error, median              {100 * statistics.median(errs):+5.1f}%")
    print(f"  total error, 90th percentile     {100 * ab[min(n - 1, int(0.9 * n))]:5.1f}%   (absolute)")
    print(f"  mean |error|                     {100 * statistics.mean(ab):5.1f}%")
    if cpl:
        print(f"  signal couplings above 5%, within 20% or 0.1 fF  {100 * sum(a or b for a, b in cpl) / len(cpl):5.1f}%"
              f"   within 20%  {100 * sum(a for a, _ in cpl) / len(cpl):5.1f}%   (n={len(cpl)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("defpath")
    ap.add_argument("--spef", required=True, help="pex's SPEF of the same DEF")
    ap.add_argument("--itf", required=True, help="the ITF fsv solves on")
    ap.add_argument("--fsv", required=True, help="the fsv_run binary (Validation/Fsv_Run.cpp)")
    ap.add_argument("--stack", default=None, help="stack made from the same ITF (default: SAMPEX_STACK)")
    ap.add_argument("--pins", default=None, help="the DEF's pins file (default: <def>.pins): its SUPPLY nets are grounded")
    ap.add_argument("--sample", type=int, default=200); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nets", default=None, help="comma list of nets instead of a sample")
    ap.add_argument("--halo", type=float, default=10.0); ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--tol", type=float, default=0.003, help="fsv's tolerance on the total (relative)")
    ap.add_argument("--threads", type=int, default=2, help="fsv threads per net")
    ap.add_argument("--jobs", type=int, default=1, help="nets solved at once")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--timeout", type=float, default=1800, help="give up on a net after this many seconds (0: never)")
    ap.add_argument("--any-stack", action="store_true", help="skip the stack-vs-ITF height check (only to test the plumbing)")
    a = ap.parse_args()
    if a.stack:
        os.environ["SAMPEX_STACK"] = a.stack
    import Stack, Window_Vs_Fc as W
    st = Stack.ACTIVE
    if not a.any_stack:
        check_heights(st, a.itf, a.fsv)
    layers = {n: (L["z"], L["z"] + L["t"]) for n, L in st.LAYERS.items()}
    t0 = time.time()
    rects = {n: [(lay, x1 / W.G, y1 / W.G, x2 / W.G, y2 / W.G) for lay, x1, y1, x2, y2 in rs]
             for n, rs in W.read_rects(a.defpath).items()}
    spef = read_spef(a.spef)
    supply = supply_nets(a.pins or a.defpath + ".pins", rects)
    print(f"{len(rects)} nets in the DEF, {len(spef)} in the SPEF, {len(supply)} supply  ({time.time() - t0:.0f} s)",
          flush=True)
    if a.nets:
        targets = [n for n in a.nets.split(",") if n]
    else:
        cand = sorted(n for n in spef if n in rects and n not in supply)
        random.Random(a.seed).shuffle(cand)
        targets = cand[:a.sample]
    idx = Index(rects)
    done = {}
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                r = json.loads(line); done[r["key"]] = r
            except (ValueError, KeyError):
                pass
    tasks, keys = [], {}
    for n in targets:
        if n not in rects:
            print(f"  {n}: not in the DEF, skipped"); continue
        win, shapes = window_of(n, rects, idx, a.halo, a.margin)
        k = key_of(n, win, shapes, a)
        keys[n] = k
        if k not in done:
            tasks.append((n, win, shapes, supply, layers, a))
    print(f"{len(targets)} nets, {len(tasks)} to solve with fsv, {a.jobs} at a time x {a.threads} threads", flush=True)
    big = sorted(tasks, key=lambda t: -len(t[2]))[:5]
    print("  largest windows: " + ", ".join(f"{t[0]} ({len(t[2])} rectangles)" for t in big), flush=True)
    with cf.ThreadPoolExecutor(max(1, a.jobs)) as ex:           # each result is printed and cached as it finishes
        for i, r in enumerate((f.result() for f in cf.as_completed([ex.submit(solve, t) for t in tasks])), 1):
            if "error" in r:
                print(f"  [{i}/{len(tasks)}] {r['net']}: fsv failed: {r['error']}", flush=True); continue
            r["key"] = keys[r["net"]]
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            done[r["key"]] = r
            print(f"  [{i}/{len(tasks)}] {r['net']:<28} {r['total']:.4f} fF  {r['boxes']} boxes  {r['sec']:.0f} s",
                  flush=True)
    report([done[keys[n]] for n in targets if n in keys and keys[n] in done], spef)


if __name__ == "__main__":
    main()