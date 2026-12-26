#!/usr/bin/env python3
"""pex on GDS-mode input against FastCap2 solved on the SAME metal (CapBench's RWCap labels cannot judge GDS mode:
its CAP3D windows are not the same layout as its window DEF plus the real cells -- no met4/met5 in some windows,
cell-internal nets missing, no vias -- see the SAMPEX README).

Per window:
  gds    window DEF + library cell GDS -> Gds_To_Def.py -> the DEF pex reads; the same rectangles (with the stack's
         layer heights) -> a CAP3D -> FastCap2
  cap3d  CapBench's own CAP3D -> FastCap2, and Cap3d_To_Def.py -> pex   (the baseline, in the same reference frame)
FastCap2 as in Ground_Plate_Study.py (the ground model's reference): the window surrounded by 8 mirror copies of its
metal (one extra conductor OUTSIDE), substrate plate grown by 10 um, layered dielectric, mesh 0.08 / 0.3.  pex with
GROUND_MIRROR ON, which matches that setup.

    python3 Validation/Gds_Vs_Fc.py W0,W1,W2 --dir ~/PEX_Tool/Capbench/small --jobs 3         # gds (resumable)
    python3 Validation/Gds_Vs_Fc.py W0,W1,W2 --dir ~/PEX_Tool/Capbench/small --source cap3d   # baseline
    python3 Validation/Gds_Vs_Fc.py --summary                                                  # pex vs FastCap2

Compared per net (fF): total = couplings to the other nets of the window + substrate (field to the mirror copies is
left out: pex does not model coupling to metal outside the window), substrate alone, and every coupling pair.
Nets within 0.5 um of the window edge are listed apart (the mirror copies are only a stand-in for the real
neighbours there).  Results: Gds_Vs_Fc.jsonl; the DEF and CAP3D of each window in Gds_Vs_Fc/.
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, json, os, statistics, subprocess, sys, time
import concurrent.futures as cf
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPEX = os.path.join(os.path.dirname(_R), "SAM_PEX")
OUT = os.path.join(HERE, "Gds_Vs_Fc.jsonl")
WORK = os.path.join(HERE, "Gds_Vs_Fc")
LIB = os.path.join(SAMPEX, "Libraries", "Sky130_Fd_Sc_Hd")
PLATE = 10.0          # substrate plate grown by this much (um), as the ground reference
EDGE = 0.5            # nets with metal closer than this to the window edge are "edge" nets
INSET = 0.45          # CapBench: the CAP3D window is the DEF die grown by this much on each side


# ------------------------------------------------------------------ geometry
def def_rects(path):
    """{net: [(layer, x1, y1, x2, y2)]} from a DEF written by Gds_To_Def.py / Cap3d_To_Def.py (flush paths)"""
    import Gds_To_Def as T
    d = T.read_def(path)
    out = defaultdict(list)
    for n in d["nets"]:
        for lay, w, steps in n["paths"]:
            pts = [s for s in steps if s[0] == "pt"]
            for p, q in zip(pts, pts[1:]):
                h = w / 2
                if abs(p[2] - q[2]) < 1e-9:
                    out[n["name"]].append((lay, min(p[1], q[1]), p[2] - h, max(p[1], q[1]), p[2] + h))
                else:
                    out[n["name"]].append((lay, p[1] - h, min(p[2], q[2]), p[1] + h, max(p[2], q[2])))
    return out, d["die"]


def write_cap3d(path, rects, die, stack):
    """the rectangles, with the stack's layer heights, as a CAP3D window (CapBench's layout: die grown by INSET,
    GROUND = the substrate plate under the window)"""
    X1, Y1, X2, Y2 = die[0] - INSET, die[1] - INSET, die[2] + INSET, die[3] + INSET
    z0, z1 = stack.SUB_Z
    L = ["<cap3d>", "<window>", "\tname gds", f"\tv1({X1:.4f},{Y1:.4f},{z0:.4f})",
         f"\tv2({X2:.4f},{Y2:.4f},{stack.MEDIA[-1][2]:.4f})", "</window>"]
    for name, eps, zt in stack.MEDIA:
        L += ["<plate_medium>", f"\tname {name}", f"\tdiel {eps}", f"\tz_top {zt:.4f}", "</plate_medium>"]

    def block(x1, y1, za, x2, y2, zb):
        return ["\t<block>", f"\t\tbasepoint({x1:.4f},{y1:.4f},{za:.4f})", f"\t\tv1({x2 - x1:.4f},0,0)",
                f"\t\tv2(0,{y2 - y1:.4f},0)", f"\t\thvector(0,0,{zb - za:.4f})", "\t</block>"]
    L += ["<conductor>", "\tname GROUND"] + block(X1, Y1, z0, X2, Y2, z1) + ["</conductor>"]
    skipped = set()
    for net, rs in rects.items():
        bl = []
        for lay, x1, y1, x2, y2 in rs:
            if lay not in stack.LAYERS:
                skipped.add(lay); continue
            z, t = stack.LAYERS[lay]["z"], stack.LAYERS[lay]["t"]
            bl += block(x1, y1, z, x2, y2, z + t)
        if bl:
            L += ["<conductor>", f"\tname {net}"] + bl + ["</conductor>"]
    L.append("</cap3d>")
    open(path, "w").write("\n".join(L) + "\n")
    return skipped


def prepare(w, a):
    """-> (def for pex, cap3d for FastCap2) of window w in the chosen source"""
    os.makedirs(os.path.join(WORK, a.source, "cap3d"), exist_ok=True)
    df = os.path.join(WORK, a.source, w + ".def")
    cp = os.path.join(WORK, a.source, "cap3d", w + ".cap3d")
    if a.source == "gds":
        import Gds_To_Def, Stack
        Gds_To_Def.convert_routed(os.path.join(a.dir, "def", w + ".def"), a.layers, a.tech_lef, [a.cells], df)
        rects, die = def_rects(df)
        write_cap3d(cp, rects, die, Stack.ACTIVE)
    else:
        import Cap3d_To_Def, shutil
        Cap3d_To_Def.to_def(os.path.join(a.dir, "cap3d", w + ".cap3d"), df, w)
        shutil.copy(os.path.join(a.dir, "cap3d", w + ".cap3d"), cp)
    return df, cp


# ------------------------------------------------------------------ solve
def solve(task):
    w, a = task
    import Ground_Plate_Study as GP
    t0 = time.time()
    df, cp = prepare(w, a)
    st = argparse.Namespace(dir=os.path.join(WORK, a.source), mesh=a.mesh, diel_mesh=a.diel_mesh, margin=1.0,
                            depth=None, tol=1e-3, uniform=None, mirror_mesh=a.mirror_mesh)
    r = GP.solve((w, PLATE, True, st))
    # pex on the same DEF
    sx = df[:-4] + ".sampex"
    p = subprocess.run([a.pex, df, a.tech, sx, "--ground=on", "--ground-mirror=on"], capture_output=True, text=True)
    if p.returncode != 0 or not os.path.exists(sx):
        raise SystemExit(f"{w}: pex failed\n{p.stderr[-800:]}")
    s = json.load(open(sx))
    names = [n["name"] for n in s["nets"]]
    pairs = defaultdict(float)
    for c in s["coupling"]:
        pairs["|".join(sorted((names[c["a"]], names[c["b"]])))] += c["side_fF"] + c["overlap_fF"]
    # which nets reach the window edge
    import Fc_Cap3d as F
    (w1, w2), _, conds = F.parse_cap3d(cp)
    edge = {n: GP.edge_dist([(b[0], b[1]) for b in bs], w1, w2) < EDGE for n, bs in conds.items() if n != "GROUND"}
    return dict(window=w, source=a.source, fc_names=r["names"], C=r["C"], fc_sec=r["sec"],
                pex_ground={n["name"]: n.get("ground_fF", 0.0) for n in s["nets"]}, pex_pairs=pairs, edge=edge,
                mesh=a.mesh, diel_mesh=a.diel_mesh, mirror_mesh=a.mirror_mesh, sec=time.time() - t0)


# ------------------------------------------------------------------ compare
def kind(n):
    if n in ("VDD", "VSS", "VPWR", "VGND"):
        return "supply"
    if n.startswith("Net.") or "/" in n:
        return "cell"
    return "routed"


def stats(errs):
    if not errs:
        return "n=0"
    ab = [abs(e) for e in errs]
    within = lambda t: 100 * sum(x <= t for x in ab) / len(ab)
    return (f"n={len(errs):5d}  mean|err| {100 * statistics.mean(ab):5.1f}%  median {100 * statistics.median(ab):5.1f}%"
            f"  mean(signed) {100 * statistics.mean(errs):+5.1f}%  within 10/20%: {within(.1):3.0f}/{within(.2):3.0f}%")


def summary(a):
    rows = [json.loads(l) for l in open(a.out) if l.strip()] if os.path.exists(a.out) else []
    if not rows:
        sys.exit(f"nothing solved yet ({a.out})")
    for src in ("cap3d", "gds"):
        R = [r for r in rows if r["source"] == src]
        if not R:
            continue
        tot, gnd, prs = defaultdict(list), [], []
        sums = defaultdict(float)
        for r in R:
            nm, C = r["fc_names"], r["C"]
            ix = {n: i for i, n in enumerate(nm)}
            g, o = ix.get("GROUND"), ix.get("OUTSIDE")
            nets = [n for n in nm if n not in ("GROUND", "OUTSIDE")]
            pc = defaultdict(float)                   # pex total per net
            for k, v in r["pex_pairs"].items():
                x, y = k.split("|")
                pc[x] += v; pc[y] += v
            for n in nets:
                i = ix[n]
                fc_c = sum(-C[i][ix[m]] for m in nets if m != n)
                fc_g = -C[i][g]
                px_g = r["pex_ground"].get(n, 0.0)
                fc_t, px_t = fc_c + fc_g, pc[n] + px_g
                sums["fc_coupling"] += fc_c / 2; sums["fc_ground"] += fc_g
                sums["fc_outside"] += -C[i][o] if o is not None else 0.0
                sums["pex_coupling"] += pc[n] / 2; sums["pex_ground"] += px_g
                if fc_t > 1e-4:
                    where = "edge" if r["edge"].get(n) else "interior"
                    tot[(kind(n), where)].append(px_t / fc_t - 1)
                    tot[(kind(n), "all")].append(px_t / fc_t - 1)
                if fc_g > 1e-4:
                    gnd.append(px_g / fc_g - 1)
            for x in range(len(nets)):
                for y in range(x + 1, len(nets)):
                    a_, b_ = nets[x], nets[y]
                    f = -C[ix[a_]][ix[b_]]
                    if f > 1e-3:                            # 1 aF and more
                        prs.append(r["pex_pairs"].get("|".join(sorted((a_, b_))), 0.0) / f - 1)
        print(f"== {src}: pex vs FastCap2 on the same metal, {len(R)} windows "
              f"(FastCap2 {sum(r['fc_sec'] for r in R) / len(R) / 60:.1f} min per window)")
        print("   TOTAL per net (couplings inside the window + substrate)")
        for k in ("routed", "cell", "supply"):
            for where in ("all", "interior", "edge"):
                if tot[(k, where)]:
                    print(f"     {k:<7} {where:<9} {stats(tot[(k, where)])}")
        print(f"   substrate per net        {stats(gnd)}")
        print(f"   coupling pairs > 1 aF    {stats(prs)}")
        print(f"   sums: coupling pex {sums['pex_coupling']:.2f} / FastCap2 {sums['fc_coupling']:.2f} fF;  substrate pex "
              f"{sums['pex_ground']:.2f} / FastCap2 {sums['fc_ground']:.2f} fF;  FastCap2 to the mirror copies "
              f"{sums['fc_outside']:.2f} fF (not in pex)")
        print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("windows", nargs="?", default="", help="comma-separated, e.g. W0,W1,W2")
    ap.add_argument("--dir", default=".", help="CapBench folder with def/ (and cap3d/ for --source cap3d)")
    ap.add_argument("--source", choices=("gds", "cap3d"), default="gds")
    ap.add_argument("--cells", default=os.path.join(LIB, "cells"), help="cell GDS folder or file")
    ap.add_argument("--tech-lef", default=os.path.join(LIB, "tech", "sky130_fd_sc_hd.tlef"))
    ap.add_argument("--layers", default=os.path.join(SAMPEX, "Tools", "Layer_Maps", "Gds_Sky130.cfg"))
    ap.add_argument("--pex", default=os.path.join(SAMPEX, "pex"))
    ap.add_argument("--tech", default=os.path.join(SAMPEX, "Tables", "Tech_Capbench.cfg"))
    ap.add_argument("--mesh", type=float, default=0.08)
    ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--mirror-mesh", type=float, default=0.15)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    a.dir, a.pex, a.tech = os.path.abspath(a.dir), os.path.abspath(a.pex), os.path.abspath(a.tech)
    if a.summary:
        summary(a); sys.exit()
    ws = [w.strip() for w in a.windows.split(",") if w.strip()]
    if not ws:
        sys.exit("give windows, e.g. W0,W1,W2 (or --summary)")
    for f, what in ((a.pex, "pex binary"), (a.tech, "tech file")) + (((a.cells, "cell GDS (Tools/Get_Sky130_Hd.sh)"),
                                                                    (a.tech_lef, "tech LEF")) if a.source == "gds" else ()):
        if not os.path.exists(f):
            sys.exit(f"no {what} at {f}")
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                r = json.loads(l); done.add((r["window"], r["source"]))
            except ValueError:
                pass
    tasks = [(w, a) for w in ws if (w, a.source) not in done]
    print(f"{len(tasks)} windows to solve ({a.source}), {a.jobs} at a time -> {a.out}", flush=True)
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        for f in cf.as_completed([ex.submit(solve, t) for t in tasks]):
            r = f.result()
            with open(a.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  {r['window']} ({r['source']}): FastCap2 {r['fc_sec'] / 60:.1f} min, {len(r['fc_names']) - 2} nets", flush=True)
    summary(a)