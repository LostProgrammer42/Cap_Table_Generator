#!/usr/bin/env python3
"""Ground step 3 (model B): how much of a wire's substrate capacitance survives as the metal around it gets denser.

A minimum-width target wire (length 1 or 3 um) on li1 / met1 / met2 / met3 sits in the middle of a square region
filled with random minimum-width rectangles (random length 0.4-4 um, random direction, width 1x or 2x min) up to a
set coverage on three layers:
    same layer  RS = 0 / 0.2 / 0.4 / 0.6   (kept at least one minimum spacing from the target)
    layer below RB = 0 / 0.3 / 0.6         (the metal layer just below; none for li1)
    layer above RA = 0 / 0.3 / 0.6         (the metal layer just above)
Two random layouts (seeds) per setting.  All surrounding metal = one conductor (REST): with it at 0 V the target's
substrate capacitance -C[target, GROUND] is exact.  Substrate plate under the whole region + 4 um.  Same stack and
low-detail mesh as steps 1-2 (Ground_Plate_Study / Ground_Ladder_Study).

Model to come out of it:  ground = isolated value x S(RS, RB, RA)   (S = this study's ratio to RS = RB = RA = 0)

    python3 Ground_Density_Study.py --list
    python3 Ground_Density_Study.py --jobs 3
    python3 Ground_Density_Study.py --summary

Results: Ground_Density_Study.jsonl (one line per case).
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, os, random, sys, time, types
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import Captable_Gen as G
import Fc_Cap3d as F

OUT = G.Stack.result_path("Ground_Density_Study.jsonl", HERE)
LAYERS = G.STACK.GROUND_LAYERS            # stack file GROUND_LAYERS (CapBench: li1 .. met3)
ORDER = G.ORDER
RS, RB, RA = (0.0, 0.2, 0.4, 0.6), (0.0, 0.3, 0.6), (0.0, 0.3, 0.6)
SPARSE_RS, SPARSE_RB, SPARSE_RA = (0.0, 0.05, 0.1), (0.0, 0.1), (0.0, 0.1)   # Dec 28: on the real Sky130 stack S falls from
# 1 (isolated) to ~0.2 already at rs = 0.2, so the grid above had nothing between; these sparse points fill that in
LENS = (1.0, 3.0)
SEEDS = (1, 2)
RES = 0.02                      # coverage raster (um)


def region_half(lay):
    """half size of the filled region: the target's height above the substrate + 4 um, at least 6 um"""
    return max(6.0, G.LAYERS[lay]["z"] - G.SUB_Z[1] + 4.0)


def fill(lay, rho, half, rng, keep_out):
    """random rectangles on `lay` until the union covers `rho` of the square [-half, half]^2; none inside keep_out"""
    if rho <= 0:
        return []
    L = G.LAYERS[lay]
    n = int(round(2 * half / RES))
    cov = np.zeros((n, n), bool)
    ko = None
    if keep_out:
        x1, y1, x2, y2 = keep_out
        ko = (x1, y1, x2, y2)
    rects, tries = [], 0
    while cov.mean() < rho and tries < 200000:
        tries += 1
        w = L["w"] * rng.choice((1, 1, 2))
        ln = rng.uniform(0.4, 4.0)
        cx, cy = rng.uniform(-half, half), rng.uniform(-half, half)
        if rng.random() < 0.5:
            r = (cx - ln / 2, cy - w / 2, cx + ln / 2, cy + w / 2)
        else:
            r = (cx - w / 2, cy - ln / 2, cx + w / 2, cy + ln / 2)
        r = (max(r[0], -half), max(r[1], -half), min(r[2], half), min(r[3], half))
        if r[2] - r[0] < w * 0.99 and r[3] - r[1] < w * 0.99:
            continue
        if ko and r[0] < ko[2] and r[2] > ko[0] and r[1] < ko[3] and r[3] > ko[1]:
            continue
        i1, i2 = int((r[0] + half) / RES), int(np.ceil((r[2] + half) / RES))
        j1, j2 = int((r[1] + half) / RES), int(np.ceil((r[3] + half) / RES))
        cov[i1:i2, j1:j2] = True
        rects.append(r)
    return rects


def case_geometry(c):
    lay, L, rs, rb, ra, seed = c["layer"], c["len"], c["rs"], c["rb"], c["ra"], c["seed"]
    rng = random.Random(f"{lay}/{L}/{rs}/{rb}/{ra}/{seed}")
    half = region_half(lay)
    w, s = G.LAYERS[lay]["w"], G.LAYERS[lay]["s"]
    target = (-L / 2, -w / 2, L / 2, w / 2)
    i = ORDER.index(lay)
    env = {}
    env[lay] = fill(lay, rs, half, rng, (target[0] - s, target[1] - s, target[2] + s, target[3] + s))
    if i > 0:
        env[ORDER[i - 1]] = fill(ORDER[i - 1], rb, half, rng, None)
    env[ORDER[i + 1]] = fill(ORDER[i + 1], ra, half, rng, None)
    return target, env, half


def cases(layers):
    out = []
    for lay in layers:
        for L in LENS:
            for rs in RS:
                for rb in (RB if ORDER.index(lay) > 0 else (0.0,)):
                    for ra in RA:
                        for seed in SEEDS:
                            if rs == rb == ra == 0 and seed != SEEDS[0]:
                                continue          # the isolated case has no randomness
                            out.append(dict(layer=lay, len=L, rs=rs, rb=rb, ra=ra, seed=seed))
        have = {(c["len"], c["rs"], c["rb"], c["ra"], c["seed"]) for c in out if c["layer"] == lay}
        for L in LENS:
            for rs in SPARSE_RS:
                for rb in (SPARSE_RB if ORDER.index(lay) > 0 else (0.0,)):
                    for ra in SPARSE_RA:
                        for seed in SEEDS:
                            if rs == rb == ra == 0 or (L, rs, rb, ra, seed) in have:
                                continue
                            out.append(dict(layer=lay, len=L, rs=rs, rb=rb, ra=ra, seed=seed))
    return out


COAT_NEAR = float(os.environ.get("SAMPEX_COAT_NEAR", "0") or 0)   # um; 0 = coat every wire (stacks with
# CONFORMAL lines only).  2 um matched coating every wire within 0.3-0.9% on three cases (Dec 28) at ~1/3 the time
# and memory.


def key(c, a):
    blob = json.dumps(([c, a.mesh, a.diel_mesh, a.margin, a.tol, G.MEDIA, G.LAYERS, G.SUB_Z, RES] + (["coat_near", COAT_NEAR] if COAT_NEAR else [])), sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def name(c):
    return f"{c['layer']}/L{c['len']:g}/S{c['rs']:g}/B{c['rb']:g}/A{c['ra']:g}/r{c['seed']}"


def run_one(task):
    c, a = task
    t0 = time.time()
    target, env, half = case_geometry(c)
    Lz = lambda l: (G.LAYERS[l]["z"], G.LAYERS[l]["z"] + G.LAYERS[l]["t"])
    z1, z2 = Lz(c["layer"])
    conds = {"T": [([target[0], target[1], z1], [target[2], target[3], z2], min(a.mesh, G.LAYERS[c["layer"]]["w"] / 2))]}
    rest = []
    for l, rs in env.items():
        za, zb = Lz(l)
        for r in rs:
            rest.append(([r[0], r[1], za], [r[2], r[3], zb], a.env_mesh))
    if rest:
        conds["REST"] = rest
    P = half + 4.0
    h = z1 - G.SUB_Z[1]
    conds["GND"] = G.graded_slab((-P, -P), (P, P), *G.SUB_Z, (-h - 1, -h - 1, h + 1, h + 1), max(0.3, h / 3), 2.0)
    window = ([-P, -P, G.SUB_Z[0]], [P, P, G.MEDIA[-1][2]])
    st = types.SimpleNamespace(mesh=a.mesh, diel_mesh=a.diel_mesh, margin=a.margin, depth=None, tol=a.tol, uniform=None)
    if COAT_NEAR:                                    # SAMPEX_COAT_NEAR: coat only the wires near the target
        st.coat_near = (target[0] - COAT_NEAR, target[1] - COAT_NEAR, target[2] + COAT_NEAR, target[3] + COAT_NEAR)
    p, _, nrect = F.build_geometry(window, G.MEDIA, conds, st, name(c))
    M = np.array(p.solve()) * 1e-6 * 1e15
    fn = [x.split("%")[0] for x in p.conductors()]
    i, g = fn.index("T"), fn.index("GND")
    cov = {l: len(r) for l, r in env.items()}
    return dict(case=name(c), key=key(c, a), **c, sub=float(-M[i][g]), self=float(M[i][i]),
                to_rest=float(-M[i][fn.index("REST")]) if "REST" in fn else 0.0, n_rects=cov, rects=nrect,
                sec=time.time() - t0)


def summary(a):
    rows = {}
    for l in open(a.out):
        if l.strip():
            r = json.loads(l); rows[r["case"]] = r
    P = ["Ground density study: share of the isolated wire's substrate capacitance that survives, S = sub / sub(0,0,0)",
         "(mean of the random layouts).  RS / RB / RA = metal coverage on the same layer / layer below / layer above.\n"]
    for lay in LAYERS:
        for L in LENS:
            iso = rows.get(f"{lay}/L{L:g}/S0/B0/A0/r{SEEDS[0]}")
            if not iso:
                continue
            g0 = iso["sub"]
            def S(rs, rb, ra):
                v = [rows[k]["sub"] for k in (f"{lay}/L{L:g}/S{rs:g}/B{rb:g}/A{ra:g}/r{sd}" for sd in SEEDS) if k in rows]
                return np.mean(v) / g0 if v else np.nan
            P.append(f"== {lay}  L {L:g} um   isolated {g0:.5f} fF ({g0 / L:.4f} fF/um incl. ends)")
            rbs = RB if ORDER.index(lay) > 0 else (0.0,)
            for ra in RA:
                P.append(f"   above {ra:g}:   " + "   ".join(
                    f"below {rb:g}: " + " ".join(f"{S(rs, rb, ra):6.3f}" for rs in RS) for rb in rbs)
                    + "     (columns: same layer " + "/".join(f"{x:g}" for x in RS) + ")")
            # does S multiply?
            errs = []
            for rs in RS:
                for rb in rbs:
                    for ra in RA:
                        if (rs > 0) + (rb > 0) + (ra > 0) < 2:
                            continue
                        full, prod = S(rs, rb, ra), S(rs, 0, 0) * S(0, rb, 0) * S(0, 0, ra)
                        if not np.isnan(full) and full > 0:
                            errs.append(prod / full - 1)
            if errs:
                P.append(f"   product of the single-layer factors vs the combined case: median {100 * np.median(errs):+.0f}%, "
                         f"worst {100 * max(errs, key=abs):+.0f}%  ({len(errs)} combinations)")
            sd = []
            for rs in RS:
                for rb in rbs:
                    for ra in RA:
                        v = [rows[k]["sub"] for k in (f"{lay}/L{L:g}/S{rs:g}/B{rb:g}/A{ra:g}/r{s}" for s in SEEDS) if k in rows]
                        if len(v) == 2 and np.mean(v) > 0:
                            sd.append(abs(v[0] - v[1]) / np.mean(v))
            if sd:
                P.append(f"   spread between the two random layouts: median {100 * np.median(sd):.0f}%, worst {100 * max(sd):.0f}%")
            P.append("")
    txt = "\n".join(P)
    open(os.path.splitext(a.out)[0] + "_Summary.txt", "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--layers", default=",".join(LAYERS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--mesh", type=float, default=0.3)
    ap.add_argument("--env-mesh", type=float, default=0.3)
    ap.add_argument("--diel-mesh", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.summary:
        summary(a); sys.exit()
    cs = cases([l.strip() for l in a.layers.split(",") if l.strip()])
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            if l.strip():
                r = json.loads(l); done.add(r["key"])
                if COAT_NEAR:                        # a case solved with every wire coated counts as done
                    done.add(r["case"])
    todo = [c for c in cs if key(c, a) not in done and name(c) not in done]
    todo = G.Stack.pending(todo, name)
    print(f"{len(cs)} cases, {len(todo)} to do, {a.jobs} at a time", flush=True)
    if a.list:
        for c in cs[:8]:
            t, env, half = case_geometry(c)
            print(f"  {name(c)}: region {2 * half:.1f} um, rectangles " + ", ".join(f"{l} {len(r)}" for l, r in env.items()))
        sys.exit()
    # small (sparse) cases first
    todo.sort(key=lambda c: (c["rs"] + c["rb"] + c["ra"], c["layer"]))
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        futs = [ex.submit(run_one, (c, a)) for c in todo]
        for k, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            with open(a.out, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(f"  [{k}/{len(todo)}] {r['case']}: {r['sub']:.5f} fF  ({r['sec']:.0f} s, total {time.time() - t0:.0f} s)",
                  flush=True)