#!/usr/bin/env python3
"""Near-miss study (Dec 31): coupling between wires on ADJACENT layers that do not overlap in plan, in realistic surroundings.

Why: on caravel (fsv), pex puts 27 scored couplings at 0 where a port pin's end is 1.2 / 2.3 um beside a wire on the next
layer, and a tie cell's li1 pin ends 0.015 um short of a met1 rail.  A near-miss term built on Dec 23 from an ISOLATED study
overshot x2 on CapBench (in real layouts most of that field ends on other metal), so this study puts the pair inside
random metal on every layer, and records the local density around the gap so pex can use the same measure.

Geometry (um), one case = one adjacent layer pair (lo, hi), one kind, which wire is on top, one distance d, one surroundings:
  A: wire on layer LA, minimum width, length 8, along x, centred at the origin (y from -wA/2 to wA/2)
  B: wire on layer LB (the other layer of the pair), minimum width, its near edge d beyond A's edge (y = wA/2 + d):
     kind TIP:  B runs along y, length 4, centred on x = 0 (B's end faces A's side)
     kind SIDE: B runs along x, length 4, centred on x = 0 (B beside A, parallel; extends the PTABLE past its 1 um reach)
  orient AB: A on the lower layer, B on the upper; orient BA: the reverse
  d: 0.15, 0.3, 0.6, 1.2, 2.4
  surroundings: OPEN (nothing else), or random rectangles (as Ground_Density_Study's fill) at density RHO 0.1 / 0.3 / 0.5
     over the pair's bounding box grown by FILL_MARGIN (3 um), on the pair's two layers and one layer below and above
     (the near-miss field stays within a few um; fill farther out changes the ground, not C_AB), seeds 1 and 2; on A's and B's
     own layers no fill rectangle within the minimum spacing of A or B (so the pair is never shorted).
     FILL RHO 0.05 / 0.1 / 0.2: fill may lie in the gap between A and B (it shields: at d 1.2, RHO 0.1 cuts C_AB ~x50).
     CLEAR RHO 0.2: the same fill but none within 0.5 um of the gap box (gap empty, metal around: the port-stub case).
Solver: FastCap2, every fill rectangle one conductor REST (panels --env-mesh 0.3 within 2 um of the pair, --far-mesh 0.8
farther); substrate plate and dielectric box to half size HALF + 4 um (NEARMISS_HALF, default 8 um: C_AB, the coupling this
study is for, is local: met1-met2 TIP d 1.2 open 0.05023 at half 8 vs 0.05003 at 24, li1-met1 SIDE d 0.3 FILL 0.05 0.18100 vs
0.17983, but 12 s vs 2,970 s; the plate size matters for a wire's ground, which this study does not fit); conformal coatings within COAT_NEAR (default 2 um,
SAMPEX_COAT_NEAR) of the pair.
Recorded per case: C_AB, A's and B's self, substrate and coupling to REST, and the covered share of each layer in two
boxes around the gap (the gap box = between A's edge and B's near edge, across B's width; grown by 0.5 and by 1.0 um),
so a pex term can be fitted on the density pex itself will measure.

    python3 Crossings/Near_Miss_Study.py --list            # cases, and the geometry of the first few
    python3 Crossings/Near_Miss_Study.py --fsv-check N     # solve case N with FastCap2 here and the same geometry with fsv
    python3 Crossings/Near_Miss_Study.py --jobs 8          # all cases (restart-safe), results Results/<stack>/Near_Miss_Study.jsonl
    python3 Crossings/Near_Miss_Study.py --summary
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, os, random, subprocess, sys, time, types
import concurrent.futures as cf
import numpy as np
import Captable_Gen as G
import Fc_Cap3d as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = G.Stack.result_path("Near_Miss_Study.jsonl", HERE)
ORDER = list(G.LAYERS)
PAIRS = [("li1", "met1"), ("met1", "met2"), ("met2", "met3"), ("met3", "met4")]
KINDS = ("TIP", "SIDE")
ORIENTS = ("AB", "BA")
DS = (0.15, 0.3, 0.6, 1.2, 2.4)
RHOS = (0.0, 0.05, 0.1, 0.2)          # FILL: fill may lie in the gap (0.1 already cuts C_AB ~x50 at d 1.2)
CLEAR_RHOS = (0.2,)                     # CLEAR: same fill, none within 0.5 um of the gap box (empty gap, metal around)
SEEDS = (1, 2)
FILL_LAYERS = [l for l in ("li1", "met1", "met2", "met3", "met4") if l in G.LAYERS]
LA_LEN, LB_LEN = 8.0, 4.0
RES = 0.02
HALF = float(os.environ.get("NEARMISS_HALF", "8"))     # Dec 31: 8 (was 24: C_AB within 0.4-0.7%, up to 250x faster)
COAT_NEAR = float(os.environ.get("SAMPEX_COAT_NEAR", "2") or 0)
FILL_MARGIN = 3.0   # fill covers the pair's bounding box grown by this (um), on the pair's layers and one layer either side
NEAR = 2.0          # fill within NEAR um of the pair: --env-mesh panels; farther: --far-mesh


def name(c):
    return f"{c['lo']}-{c['hi']}/{c['kind']}/{c['orient']}/d{c['d']:g}/{c.get('surr', 'FILL')}{c['rho']:g}/r{c['seed']}"


def cases():
    out = []
    for lo, hi in PAIRS:
        for kind in KINDS:
            for orient in ORIENTS:
                for d in DS:
                    for rho in RHOS:
                        for seed in (SEEDS if rho > 0 else SEEDS[:1]):
                            out.append(dict(lo=lo, hi=hi, kind=kind, orient=orient, d=d, surr="FILL", rho=rho, seed=seed))
                    for rho in CLEAR_RHOS:
                        for seed in SEEDS:
                            out.append(dict(lo=lo, hi=hi, kind=kind, orient=orient, d=d, surr="CLEAR", rho=rho, seed=seed))
    return out


def fill(lay, rho, box, rng, keep_out):
    """random rectangles on `lay` until the union covers `rho` of box (x1, y1, x2, y2); none touching a keep_out box"""
    if rho <= 0:
        return []
    L = G.LAYERS[lay]
    bx1, by1, bx2, by2 = box
    nx, ny = int(round((bx2 - bx1) / RES)), int(round((by2 - by1) / RES))
    cov = np.zeros((nx, ny), bool)
    rects, tries = [], 0
    while cov.mean() < rho and tries < 200000:
        tries += 1
        w = L["w"] * rng.choice((1, 1, 2))
        ln = rng.uniform(0.4, 4.0)
        cx, cy = rng.uniform(bx1, bx2), rng.uniform(by1, by2)
        r = (cx - ln / 2, cy - w / 2, cx + ln / 2, cy + w / 2) if rng.random() < 0.5 else (cx - w / 2, cy - ln / 2, cx + w / 2, cy + ln / 2)
        r = (max(r[0], bx1), max(r[1], by1), min(r[2], bx2), min(r[3], by2))
        if r[2] - r[0] < w * 0.99 and r[3] - r[1] < w * 0.99:
            continue
        if any(r[0] < k[2] and r[2] > k[0] and r[1] < k[3] and r[3] > k[1] for k in keep_out):
            continue
        i1, i2 = int((r[0] - bx1) / RES), int(np.ceil((r[2] - bx1) / RES))
        j1, j2 = int((r[1] - by1) / RES), int(np.ceil((r[3] - by1) / RES))
        cov[i1:i2, j1:j2] = True
        rects.append(r)
    return rects


def case_geometry(c):
    la, lb = (c["lo"], c["hi"]) if c["orient"] == "AB" else (c["hi"], c["lo"])
    wa, wb = G.LAYERS[la]["w"], G.LAYERS[lb]["w"]
    A = (-LA_LEN / 2, -wa / 2, LA_LEN / 2, wa / 2)
    y0 = wa / 2 + c["d"]
    B = (-wb / 2, y0, wb / 2, y0 + LB_LEN) if c["kind"] == "TIP" else (-LB_LEN / 2, y0, LB_LEN / 2, y0 + wb)
    half = FILL_MARGIN
    region = (min(A[0], B[0]) - FILL_MARGIN, min(A[1], B[1]) - FILL_MARGIN, max(A[2], B[2]) + FILL_MARGIN, max(A[3], B[3]) + FILL_MARGIN)
    rng = random.Random(name(c))
    env = {}
    i0, i1 = ORDER.index(c["lo"]) - 1, ORDER.index(c["hi"]) + 1
    gap = (B[0], A[3], B[2], B[1])          # between A's edge and B's near edge, across B's width
    for lay in [l for l in FILL_LAYERS if i0 <= ORDER.index(l) <= i1]:
        s = G.LAYERS[lay]["s"]
        keep = [(gap[0] - 0.5, gap[1] - 0.5, gap[2] + 0.5, gap[3] + 0.5)] if c.get("surr") == "CLEAR" else []
        if lay == la: keep.append((A[0] - s, A[1] - s, A[2] + s, A[3] + s))
        if lay == lb: keep.append((B[0] - s, B[1] - s, B[2] + s, B[3] + s))
        r = fill(lay, c["rho"], region, rng, keep)
        if r: env[lay] = r
    return la, lb, A, B, env, half, gap


def coverage(env, box):
    """covered share of box on each fill layer (exact on rectangles, by a fine raster)"""
    x1, y1, x2, y2 = box
    nx, ny = max(1, int((x2 - x1) / RES)), max(1, int((y2 - y1) / RES))
    xs = x1 + (np.arange(nx) + 0.5) * (x2 - x1) / nx; ys = y1 + (np.arange(ny) + 0.5) * (y2 - y1) / ny
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    out = {}
    for lay in FILL_LAYERS:
        m = np.zeros(X.shape, bool)
        for r in env.get(lay, []):
            m |= (X >= r[0]) & (X <= r[2]) & (Y >= r[1]) & (Y <= r[3])
        out[lay] = round(float(m.mean()), 4)
    return out


def key(c, a):
    blob = json.dumps([c, a.mesh, a.env_mesh, a.far_mesh, NEAR, FILL_MARGIN, a.diel_mesh, a.margin, a.tol, HALF, COAT_NEAR, G.MEDIA, G.LAYERS, G.SUB_Z, RES, LA_LEN, LB_LEN], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def run_one(task):
    c, a = task
    t0 = time.time()
    la, lb, A, B, env, half, gap = case_geometry(c)
    Lz = lambda l: (G.LAYERS[l]["z"], G.LAYERS[l]["z"] + G.LAYERS[l]["t"])
    conds = {"A": [([A[0], A[1], Lz(la)[0]], [A[2], A[3], Lz(la)[1]], min(a.mesh, G.LAYERS[la]["w"] / 2))],
             "B": [([B[0], B[1], Lz(lb)[0]], [B[2], B[3], Lz(lb)[1]], min(a.mesh, G.LAYERS[lb]["w"] / 2))]}
    near = (min(A[0], B[0]) - NEAR, min(A[1], B[1]) - NEAR, max(A[2], B[2]) + NEAR, max(A[3], B[3]) + NEAR)
    close = lambda r: r[0] < near[2] and r[2] > near[0] and r[1] < near[3] and r[3] > near[1]
    rest = [([r[0], r[1], Lz(l)[0]], [r[2], r[3], Lz(l)[1]], a.env_mesh if close(r) else a.far_mesh) for l, rs in env.items() for r in rs]
    if rest:
        conds["REST"] = rest
    P = HALF + 4.0
    h = min(Lz(la)[0], Lz(lb)[0]) - G.SUB_Z[1]
    fine = (min(A[0], B[0]) - h - 1, min(A[1], B[1]) - h - 1, max(A[2], B[2]) + h + 1, max(A[3], B[3]) + h + 1)
    conds["GND"] = G.graded_slab((-P, -P), (P, P), *G.SUB_Z, fine, max(0.3, h / 3), 2.0)
    window = ([-P, -P, G.SUB_Z[0]], [P, P, G.MEDIA[-1][2]])
    st = types.SimpleNamespace(mesh=a.mesh, diel_mesh=a.diel_mesh, margin=a.margin, depth=None, tol=a.tol, uniform=None)
    if COAT_NEAR:
        st.coat_near = (min(A[0], B[0]) - COAT_NEAR, min(A[1], B[1]) - COAT_NEAR, max(A[2], B[2]) + COAT_NEAR, max(A[3], B[3]) + COAT_NEAR)
    p, _, nrect = F.build_geometry(window, G.MEDIA, conds, st, name(c))
    M = np.array(p.solve()) * 1e-6 * 1e15
    fn = [x.split("%")[0] for x in p.conductors()]
    i, j, g = fn.index("A"), fn.index("B"), fn.index("GND")
    k = fn.index("REST") if "REST" in fn else None
    grow = lambda b, e: (b[0] - e, b[1] - e, b[2] + e, b[3] + e)
    return dict(case=name(c), key=key(c, a), **c, half=HALF, LA=la, LB=lb, AB=float(-M[i][j]), selfA=float(M[i][i]), selfB=float(M[j][j]),
                subA=float(-M[i][g]), subB=float(-M[j][g]), restA=float(-M[i][k]) if k is not None else 0.0,
                restB=float(-M[j][k]) if k is not None else 0.0, cov05=coverage(env, grow(gap, 0.5)), cov10=coverage(env, grow(gap, 1.0)),
                n_fill={l: len(r) for l, r in env.items()}, rects=nrect, sec=time.time() - t0)


def fsv_check(idx, a):
    """case idx: FastCap2 here, and the same geometry (fill as one grounded-free net REST) with fsv"""
    c = cases()[idx]
    la, lb, A, B, env, half, gap = case_geometry(c)
    Lz = lambda l: (G.LAYERS[l]["z"], G.LAYERS[l]["z"] + G.LAYERS[l]["t"])
    g = f"/tmp/nearmiss_check_{idx}.g"
    with open(g, "w") as f:
        f.write("solve A\nnet A\nbox %g %g %g %g %g %g\n" % (A[0], A[1], Lz(la)[0], A[2], A[3], Lz(la)[1]))
        f.write("net B\nbox %g %g %g %g %g %g\n" % (B[0], B[1], Lz(lb)[0], B[2], B[3], Lz(lb)[1]))
        if env:
            f.write("net REST\n")
            for l, rs in env.items():
                for r in rs: f.write("box %g %g %g %g %g %g\n" % (r[0], r[1], Lz(l)[0], r[2], r[3], Lz(l)[1]))
    fsv = os.environ.get("FSV", os.path.expanduser("~/fsv_run")); itf = os.environ.get("ITF", os.path.expanduser("~/OpenROAD/openroad/fsv/test/sky130.itf"))
    fs = subprocess.run([fsv, itf, g, "0.003", "2"], capture_output=True, text=True).stdout
    row = [l for l in fs.splitlines() if l.startswith("ROW")][0].split()
    get = lambda t: float(row[row.index(t) + 1]) if t in row else 0.0
    r = run_one((c, a))
    print(f"{name(c)}: C_AB FastCap2 {r['AB']:.5f} fsv {get('C(B)'):.5f} | A total {r['selfA']:.5f} / {float(row[3]):.5f} | "
          f"A substrate {r['subA']:.5f} / {get('ground'):.5f} | A to fill {r['restA']:.5f} / {get('C(REST)'):.5f}  ({r['sec']:.0f} s)")


def summary(a):
    rows = {}
    for l in open(a.out):
        if l.strip():
            r = json.loads(l)
            if r.get("half", 24.0) == HALF:          # results solved with another plate size are kept but not mixed in
                rows[r["case"]] = r
    P = [f"solved {len(rows)} of {len(cases())} cases at plate half {HALF:g} um (C_AB in fF; columns d = " + " ".join(f"{d:g}" for d in DS) + " um)"]
    for lo, hi in PAIRS:
        for kind in KINDS:
            for orient in ORIENTS:
                P.append(f"{lo}-{hi} {kind} {orient}:")
                for surr, rhos in (("FILL", RHOS), ("CLEAR", CLEAR_RHOS)):
                    for rho in rhos:
                        vals = []
                        for d in DS:
                            v = [rows[k]["AB"] for k in (f"{lo}-{hi}/{kind}/{orient}/d{d:g}/{surr}{rho:g}/r{s}" for s in (SEEDS if rho > 0 else SEEDS[:1])) if k in rows]
                            vals.append(f"{np.mean(v):8.5f}" if v else "       -")
                        P.append(f"   {surr:5s} {rho:<4g}" + " ".join(vals))
    txt = "\n".join(P)
    open(os.path.splitext(a.out)[0] + "_Summary.txt", "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--fsv-check", type=int, default=None, metavar="N")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--mesh", type=float, default=0.3); ap.add_argument("--env-mesh", type=float, default=0.3); ap.add_argument("--far-mesh", type=float, default=0.8)
    ap.add_argument("--diel-mesh", type=float, default=1.0); ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--tol", type=float, default=1e-3); ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.summary:
        summary(a); sys.exit()
    if a.fsv_check is not None:
        fsv_check(a.fsv_check, a); sys.exit()
    cs = cases()
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            if l.strip():
                done.add(json.loads(l)["key"])
    todo = [c for c in cs if key(c, a) not in done]
    if os.environ.get("NEARMISS_RHO"):                    # "lo,hi": only cases with lo <= RHO <= hi (the run script's two phases)
        lo, hi = map(float, os.environ["NEARMISS_RHO"].split(","))
        todo = [c for c in todo if lo <= c["rho"] <= hi]
    if a.list:
        print(f"{len(cs)} cases, {len(todo)} to do")
        for k, c in enumerate(cs[:: max(1, len(cs) // 12)]):
            la, lb, A, B, env, half, gap = case_geometry(c)
            print(f"  {name(c)}: A {la} {A}, B {lb} {B}, region {2 * half:.1f} um, fill " + ", ".join(f"{l} {len(r)}" for l, r in env.items()))
        sys.exit()
    todo.sort(key=lambda c: (c["rho"], c["lo"]))          # open cases first
    if os.environ.get("NEARMISS_LIMIT"):                  # tests of the run script only
        todo = todo[:int(os.environ["NEARMISS_LIMIT"])]
    print(f"{len(cs)} cases, {len(todo)} solves to run, {a.jobs} at a time -> {a.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        futs = [ex.submit(run_one, (c, a)) for c in todo]
        for k, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            with open(a.out, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(f"  [{k}/{len(todo)}] {r['case']:<40} C_AB={r['AB']:.5f} fF  {r['sec']:.0f} s (total {time.time() - t0:.0f} s)", flush=True)
    summary(a)
