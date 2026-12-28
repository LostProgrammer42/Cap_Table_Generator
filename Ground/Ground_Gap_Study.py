#!/usr/bin/env python3
"""Ground step 3b: does the distance to the nearest same-layer neighbour matter, beyond coverage?

Why: model B (isolated ground x S(coverage)) built from Ground_Density_Study is about x2 too high on real nets.
At the same coverage, real nets have their neighbours much closer (routing tracks and packed cells: mean gap about
1.6-2 x minimum spacing) than the random fill of the density study (about 3.5-4 x).  Near metal shields more.

Setup = the density study's (same stack, region, mesh, REST conductor, plate), with one change on the target's layer:
    neighbour tracks  minimum-width wires parallel to the target at a set gap G = 1 / 1.5 / 2.5 / 4 x min spacing,
                      on one side or both sides, each running past both target ends by a random 0.5-2 um
    random fill       the rest of the same-layer coverage (RS = 0.2 / 0.4), never closer than G to the target
    below / above     RB = 0 / 0.3 (none for li1), RA = 0 / 0.3, random fill as before
One random layout per setting.  448 cases.

Each result also stores the MEASURED features, computed by the same code the model uses on real layouts
(features() below): same-layer coverage in the ring around the wire, mean edge gap, share of outline with metal
within 2 spacings, below/above coverage of the footprint.  The model is then fitted on measured features using this
study and the density study together (python3 Ground_Gap_Study.py --features-density adds them to the density cases).

    python3 Ground_Gap_Study.py --list
    python3 Ground_Gap_Study.py --jobs 3
    python3 Ground_Gap_Study.py --summary

Results: Ground_Gap_Study.jsonl (one line per case).  Needs Ground_Density_Study.py, Captable_Gen.py, Fc_Cap3d.py
in the same folder (and Ground_Density_Study.jsonl for the comparison in --summary).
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
import Ground_Density_Study as D

OUT = G.Stack.result_path("Ground_Gap_Study.jsonl", HERE)
LAYERS = D.LAYERS
ORDER = D.ORDER
RS, RB, RA = (0.2, 0.4), (0.0, 0.3), (0.0, 0.3)
GAPS = (1.0, 1.5, 2.5, 4.0)           # x minimum spacing
SIDES = (1, 2)
LENS = D.LENS
SEED = 1
H = 0.02                              # feature raster (um), same as the model


# ---------------------------------------------------------------- features (shared with the model)
def _dist(m):
    from scipy.ndimage import distance_transform_edt
    return distance_transform_edt(~m)


def edge_pixels(m):
    p = np.pad(m, 1)
    inner = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m & ~inner


def features(m, others, below, above, lay):
    """m = own wire on `lay`; others = other metal on `lay`; below = all metal on lower layers; above = metal on the
    layer just above.  All rasters at H, same shape.  Returns rs, gap (x min spacing), near, rb, ra."""
    s = G.LAYERS[lay]["s"]
    h = G.LAYERS[lay]["z"] - G.SUB_Z[1]
    foot = _dist(m) <= h / H
    ring = foot & ~m
    rs = float((others & ring).sum() / max(ring.sum(), 1))
    e = edge_pixels(m)
    if others.any():
        de = _dist(others)[e] * H
        gap = float(np.minimum(de, h).mean()) / s
        near = float(np.mean(de <= 2 * s + H))
    else:
        gap, near = h / s, 0.0
    rb = float((below & foot).sum() / foot.sum()) if below is not None else 0.0
    ra = float((above & foot).sum() / foot.sum()) if above is not None else 0.0
    return dict(f_rs=rs, f_gap=gap, f_near=near, f_rb=rb, f_ra=ra)


def raster(rects, half):
    n = int(round(2 * half / H))
    a = np.zeros((n, n), bool)
    for r in rects:
        i1, i2 = int(round((r[0] + half) / H)), int(round((r[2] + half) / H))
        j1, j2 = int(round((r[1] + half) / H)), int(round((r[3] + half) / H))
        a[max(i1, 0):min(i2, n), max(j1, 0):min(j2, n)] = True
    return a


def case_features(lay, target, env, half):
    i = ORDER.index(lay)
    m = raster([target], half)
    oth = raster(env.get(lay, []), half) & ~m
    below = raster(env[ORDER[i - 1]], half) if i > 0 and ORDER[i - 1] in env else None
    above = raster(env.get(ORDER[i + 1], []), half)
    return features(m, oth, below, above, lay)


# ---------------------------------------------------------------- geometry
def case_geometry(c):
    lay, L, rs, rb, ra, gx, sides = c["layer"], c["len"], c["rs"], c["rb"], c["ra"], c["gap"], c["sides"]
    rng = random.Random(f"gap/{lay}/{L}/{rs}/{rb}/{ra}/{gx}/{sides}/{c['seed']}")
    half = D.region_half(lay)
    w, s = G.LAYERS[lay]["w"], G.LAYERS[lay]["s"]
    g = gx * s
    target = (-L / 2, -w / 2, L / 2, w / 2)
    tracks = []
    for sgn in ((1, -1) if sides == 2 else (rng.choice((1, -1)),)):
        e1, e2 = rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.0)
        y = sgn * (w / 2 + g + w / 2)
        tracks.append((-L / 2 - e1, y - w / 2, L / 2 + e2, y + w / 2))
    # coverage the tracks already give over the region; the random fill tops it up to rs (never closer than g)
    n = int(round(2 * half / H))
    have = raster(tracks, half).mean()
    ko = (target[0] - g, target[1] - g, target[2] + g, target[3] + g)
    extra = D.fill(lay, max(0.0, rs - have), half, rng, ko) if rs > have else []
    i = ORDER.index(lay)
    env = {lay: tracks + extra}
    if i > 0:
        env[ORDER[i - 1]] = D.fill(ORDER[i - 1], rb, half, rng, None)
    env[ORDER[i + 1]] = D.fill(ORDER[i + 1], ra, half, rng, None)
    return target, env, half


def cases(layers):
    out = []
    for lay in layers:
        for L in LENS:
            for rs in RS:
                for rb in (RB if ORDER.index(lay) > 0 else (0.0,)):
                    for ra in RA:
                        for gx in GAPS:
                            for sd in SIDES:
                                out.append(dict(layer=lay, len=L, rs=rs, rb=rb, ra=ra, gap=gx, sides=sd, seed=SEED))
    return out


COAT_NEAR = float(os.environ.get("SAMPEX_COAT_NEAR", "0") or 0)   # um; 0 = coat every wire (stacks with
# CONFORMAL lines only).  2 um matched coating every wire within 0.3-0.9% on three cases (Dec 28) at ~1/3 the time
# and memory.


def key(c, a):
    blob = json.dumps(([c, a.mesh, a.env_mesh, a.diel_mesh, a.margin, a.tol, G.MEDIA, G.LAYERS, G.SUB_Z] + (["coat_near", COAT_NEAR] if COAT_NEAR else [])), sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def name(c):
    return f"{c['layer']}/L{c['len']:g}/S{c['rs']:g}/B{c['rb']:g}/A{c['ra']:g}/G{c['gap']:g}/n{c['sides']}"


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
    return dict(case=name(c), key=key(c, a), **c, sub=float(-M[i][g]), self=float(M[i][i]),
                to_rest=float(-M[i][fn.index("REST")]) if "REST" in fn else 0.0,
                n_rects={l: len(r) for l, r in env.items()}, rects=nrect, sec=time.time() - t0,
                **case_features(c["layer"], target, env, half))


# ---------------------------------------------------------------- reports
def iso_values(path):
    iso = {}
    for l in open(path):
        if l.strip():
            r = json.loads(l)
            if r["rs"] == r["rb"] == r["ra"] == 0:
                iso[(r["layer"], r["len"])] = r["sub"]
    return iso


def density_rows(path):
    rows = {}
    for l in open(path):
        if l.strip():
            r = json.loads(l); rows[r["case"]] = r
    return rows


def summary(a):
    dpath = os.path.join(os.path.dirname(a.out), "Ground_Density_Study.jsonl")
    if not os.path.exists(dpath):
        sys.exit("needs Ground_Density_Study.jsonl next to the results (for the isolated values and the comparison)")
    iso, drows = iso_values(dpath), density_rows(dpath)
    rows = [json.loads(l) for l in open(a.out) if l.strip()]
    P = ["Ground gap study: S = sub / isolated sub, with neighbour tracks at a set gap (x min spacing).",
         "'random' = the density study at the same coverage (mean of its 2 layouts, neighbours ~3.5-4 x spacing away).",
         "Columns: gap 1 / 1.5 / 2.5 / 4 x spacing; '1s' = track on one side, '2s' = both sides.\n"]
    for lay in LAYERS:
        for L in LENS:
            g0 = iso.get((lay, L))
            sel = [r for r in rows if r["layer"] == lay and r["len"] == L]
            if not g0 or not sel:
                continue
            P.append(f"== {lay}  L {L:g} um   (isolated {g0:.5f} fF)")
            for rb in (RB if ORDER.index(lay) > 0 else (0.0,)):
                for ra in RA:
                    for rs in RS:
                        dv = [drows[k]["sub"] for k in (f"{lay}/L{L:g}/S{rs:g}/B{rb:g}/A{ra:g}/r{sd}" for sd in D.SEEDS)
                              if k in drows]
                        dS = f"{np.mean(dv) / g0:6.3f}" if dv else "   n/a"
                        cells = []
                        for sd in SIDES:
                            v = []
                            for gx in GAPS:
                                r = [x for x in sel if x["rs"] == rs and x["rb"] == rb and x["ra"] == ra and x["gap"] == gx
                                     and x["sides"] == sd]
                                v.append(f"{r[0]['sub'] / g0:6.3f}" if r else "     -")
                            cells.append(f"{sd}s:" + "".join(v))
                        P.append(f"   same {rs:g} below {rb:g} above {ra:g}:  random {dS}   " + "   ".join(cells))
            P.append("")
    # how much does closeness explain, at the same measured coverage?  (all cases, both studies)
    P.append("Effect of the gap at fixed nominal coverage: S(gap 1, both sides) / S(random), median by layer:")
    for lay in LAYERS:
        q = []
        for r in rows:
            if r["layer"] == lay and r["gap"] == 1.0 and r["sides"] == 2:
                dv = [drows[k]["sub"] for k in (f"{lay}/L{r['len']:g}/S{r['rs']:g}/B{r['rb']:g}/A{r['ra']:g}/r{sd}"
                                                 for sd in D.SEEDS) if k in drows]
                if dv and np.mean(dv) > 0:
                    q.append(r["sub"] / np.mean(dv))
        if q:
            P.append(f"   {lay}: x{np.median(q):.2f}  (range {min(q):.2f}-{max(q):.2f}, {len(q)} settings)")
    txt = "\n".join(P)
    open(os.path.splitext(a.out)[0] + "_Summary.txt", "w").write(txt + "\n")
    print(txt)


def features_density(a):
    """add measured features to the density study's results (no solving; same random layouts rebuilt from seeds)"""
    dpath = os.path.join(os.path.dirname(a.out), "Ground_Density_Study.jsonl")
    outp = os.path.splitext(dpath)[0] + "_Features.jsonl"
    with open(outp, "w") as fh:
        for l in open(dpath):
            if not l.strip():
                continue
            r = json.loads(l)
            c = {k: r[k] for k in ("layer", "len", "rs", "rb", "ra", "seed")}
            t, env, half = D.case_geometry(c)
            r.update(case_features(c["layer"], t, env, half))
            fh.write(json.dumps(r) + "\n")
    print("wrote", outp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--features-density", action="store_true")
    ap.add_argument("--layers", default=",".join(LAYERS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="solve only the first N cases (smoke test)")
    ap.add_argument("--mesh", type=float, default=0.3)
    ap.add_argument("--env-mesh", type=float, default=0.3)
    ap.add_argument("--diel-mesh", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.summary:
        summary(a); sys.exit()
    if a.features_density:
        features_density(a); sys.exit()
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
        for c in cs[:: max(1, len(cs) // 12)]:
            t, env, half = case_geometry(c)
            f = case_features(c["layer"], t, env, half)
            print(f"  {name(c)}: rectangles " + ", ".join(f"{l} {len(r)}" for l, r in env.items())
                  + f"  | measured: same {f['f_rs']:.2f}, gap {f['f_gap']:.1f}x, near {100 * f['f_near']:.0f}%, "
                    f"below {f['f_rb']:.2f}, above {f['f_ra']:.2f}")
        sys.exit()
    # cheap layers first, so results come in early
    todo.sort(key=lambda c: (ORDER.index(c["layer"]), c["rs"] + c["rb"] + c["ra"]))
    if a.limit:
        todo = todo[:a.limit]
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        futs = [ex.submit(run_one, (c, a)) for c in todo]
        for k, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            with open(a.out, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(f"  [{k}/{len(todo)}] {r['case']}: {r['sub']:.5f} fF  gap {r['f_gap']:.1f}x  "
                  f"({r['sec']:.0f} s, total {time.time() - t0:.0f} s)", flush=True)