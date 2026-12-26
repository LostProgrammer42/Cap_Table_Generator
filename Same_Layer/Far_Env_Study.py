#!/usr/bin/env python3
"""Far same-layer rows and the metal under / over the gap (Study A, Dec 26).

The far rows (stack FAR_SPACINGS <layer>, wider than HALO) are solved with nothing above or below the pair (ENV NONE),
but at wide spacing the metal under the gap takes much of the field.  met3, 0.3 um wires 3 um apart: 0.0288 fF/um
alone; a full plane on met2 0.0156 (-46%), on met1 0.0214 (-26%), on li1 0.0244 (-15%).  So the factor depends on
how deep the nearest metal lies, not only on the next layer (which CAP_ENV looks at).

Cases, for every layer with far rows past HALO, at its minimum width and each such spacing:
    NONE                          the reference (same geometry and solver settings as Captable_Far's far rows)
    plane BELOW at depth 1..3     a full plane 1, 2 or 3 layers below (when that layer exists); ABOVE at depth 1..2
  and at one middle spacing, partial cover below at depth 1 and 2: stripes of the plane layer's metal covering 25% /
  50%, along the wires and across them (how the factor grows with cover).
Per-um values from the far rows' two long lines (FAR_LENGTHS x spacing), mesh as the far rows (FAR_MESH).

Table (appended to the captable by --write, read by pex FAR_ENV ON):
    FARENV <layer> SIDE BELOW|ABOVE DEPTH <d>          rows: <spacing> <factor>   (factor = per-um with the plane /
    END                                                                            per-um with nothing)
    FARCOVER <layer> SIDE BELOW DEPTH <d>              rows: <cover> <share>      (share = (1 - f(cover)) /
    END                                                                            (1 - f(full plane)), both orientations
                                                                                    averaged; 0 at 0, 1 at 1)

    python3 Same_Layer/Far_Env_Study.py --list
    python3 Same_Layer/Far_Env_Study.py --jobs 8
    python3 Same_Layer/Far_Env_Study.py --summary
    python3 Same_Layer/Far_Env_Study.py --write Captable_X.cfg     # appends the FARENV / FARCOVER blocks
Results: Far_Env_Study.jsonl (one line per solve; safe to stop and rerun).
"""
import os as _os, sys as _sys
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, hashlib, json, os, sys, time
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Captable_Gen as G

OUT = G.Stack.result_path("Far_Env_Study.jsonl", HERE)
ORDER, LAYERS, STACK = G.ORDER, G.LAYERS, G.STACK
DEPTHS_BELOW, DEPTHS_ABOVE = (1, 2, 3), (1, 2)
COVERS, ORIENTS = (0.25, 0.5), ("ALONG", "ACROSS")


def far_layers():
    """{layer: [spacings past HALO]} -- every layer with far rows (CAPTABLE layers and FAR_ONLY layers)"""
    out = {}
    for lay in STACK.CAPTABLE_LAYERS:
        sp = [s for s in STACK.far_spacings(lay) if STACK.far_long(s)]
        if sp: out[lay] = sp
    for lay, sps in STACK.FAR_ONLY.items():
        sp = [s for s in sps if STACK.far_long(s)]
        if sp: out[lay] = sp
    return out


def make_cases():
    C = {}
    for lay, sps in far_layers().items():
        i, w = ORDER.index(lay), G.WIDTHS[lay][0]
        for s in sps:
            C[f"{lay}/s{s:g}/NONE"] = dict(layer=lay, w=w, s=s, state="NONE", side=None, depth=0, cover=1.0, orient=None)
            for side, depths in (("BELOW", DEPTHS_BELOW), ("ABOVE", DEPTHS_ABOVE)):
                for d in depths:
                    j = i - d if side == "BELOW" else i + d
                    if 0 <= j < len(ORDER):
                        C[f"{lay}/s{s:g}/{side}{d}"] = dict(layer=lay, w=w, s=s, state="NONE", side=side, depth=d, cover=1.0, orient=None)
        mid = sps[len(sps) // 2]
        for d in (1, 2):
            if i - d < 0:
                continue
            for cov in COVERS:
                for o in ORIENTS:
                    C[f"{lay}/s{mid:g}/BELOW{d}/c{cov:g}/{o}"] = dict(layer=lay, w=w, s=mid, state="NONE", side="BELOW",
                                                                     depth=d, cover=cov, orient=o)
    return C


CASES = make_cases()


def args_ns(a):
    a.smoke = False; a.width_any = False
    return a


def key(cid, c, L, a):
    st = G.settings(a, c)
    blob = json.dumps(["FARENV1", c, round(L, 6), st.mesh, st.diel_mesh, st.margin, st.depth, st.tol, G.MEDIA, G.LAYERS,
                       G.SUB_Z, G.MARGIN], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def build(c, L, mesh):
    """the far-row pair (Captable_Gen.build, ENV NONE) plus the plane or stripes of the chosen layer"""
    window, conds = G.build(c, L, mesh)
    if c["side"] is None:
        return window, conds
    i = ORDER.index(c["layer"])
    pl = LAYERS[ORDER[i - c["depth"] if c["side"] == "BELOW" else i + c["depth"]]]
    z1, z2 = pl["z"], pl["z"] + pl["t"]
    w, s, wB = c["w"], c["s"], c["w"]
    X1, X2, Y1, Y2 = -G.MARGIN, L + G.MARGIN, -G.MARGIN, w + s + wB + G.MARGIN
    m = min(mesh, w / 2)
    lay = LAYERS[c["layer"]]
    h = (z1 - (lay["z"] + lay["t"])) if c["side"] == "ABOVE" else (lay["z"] - z2)
    if c["cover"] >= 1.0:
        gr = h + 0.2
        conds["ENV"] = G.graded_slab((X1, Y1), (X2, Y2), z1, z2, (-gr, -gr, L + gr, w + s + wB + gr),
                                     max(2 * m, h / 3), max(8 * m, h))
    else:   # stripes of the plane layer's minimum width x 2, at the pitch that gives the cover
        sw = 2 * pl["w"]
        pitch = sw / c["cover"]
        boxes, pm = [], max(2 * m, min(sw / 2, h / 3))
        if c["orient"] == "ALONG":      # stripes run along the wires (x)
            y = Y1
            while y + sw <= Y2 + 1e-9:
                boxes.append(([X1, y, z1], [X2, y + sw, z2], pm)); y += pitch
        else:                           # across the wires (y)
            x = X1
            while x + sw <= X2 + 1e-9:
                boxes.append(([x, Y1, z1], [x + sw, Y2, z2], pm)); x += pitch
        conds["ENV"] = boxes
    return window, conds


def run_one(task):
    cid, c, L, a = task
    import Fc_Cap3d
    st = G.settings(a, c)
    window, conds = build(c, L, st.mesh)
    t0 = time.time()
    p, names, nrect = Fc_Cap3d.build_geometry(window, G.MEDIA, conds, st, cid)
    C = np.array(p.solve()) * 1e-6 * 1e15
    fn = [n.split("%")[0] for n in p.conductors()]
    iA = fn.index("A")
    row = {n: float(-C[iA, j]) for j, n in enumerate(fn) if j != iA}
    return dict(case=cid, L=L, key=key(cid, c, L, a), AB=row["B"], rowA=row, rects=nrect, sec=time.time() - t0)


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


def per_um(res, a):
    out = {}
    for cid, c in CASES.items():
        L1, L2 = G.lengths(a, c)
        r1, r2 = res.get(key(cid, c, L1, a)), res.get(key(cid, c, L2, a))
        if r1 and r2:
            out[cid] = dict(ab=(r2["AB"] - r1["AB"]) / (L2 - L1),
                            env=(r2["rowA"].get("ENV", 0.0) - r1["rowA"].get("ENV", 0.0)) / (L2 - L1))
    return out


def tables(res, a):
    """-> farenv {(layer, side, depth): [(s, factor)]}, cover {(layer, depth): [(cover, share)]}"""
    pu = per_um(res, a)
    farenv, cover = {}, {}
    for lay, sps in far_layers().items():
        for side, depths in (("BELOW", DEPTHS_BELOW), ("ABOVE", DEPTHS_ABOVE)):
            for d in depths:
                rows = []
                for s in sps:
                    n, e = pu.get(f"{lay}/s{s:g}/NONE"), pu.get(f"{lay}/s{s:g}/{side}{d}")
                    if n and e and n["ab"] > 0:
                        rows.append((s, e["ab"] / n["ab"]))
                if rows:
                    farenv[(lay, side, d)] = rows
        mid = sps[len(sps) // 2]
        for d in (1, 2):
            n, full = pu.get(f"{lay}/s{mid:g}/NONE"), pu.get(f"{lay}/s{mid:g}/BELOW{d}")
            if not (n and full) or n["ab"] <= 0 or full["ab"] >= n["ab"]:
                continue
            rows = [(0.0, 0.0)]
            for cov in COVERS:
                v = [pu.get(f"{lay}/s{mid:g}/BELOW{d}/c{cov:g}/{o}") for o in ORIENTS]
                if all(v):
                    shares = [(1 - x["ab"] / n["ab"]) / (1 - full["ab"] / n["ab"]) for x in v]
                    rows.append((cov, max(0.0, min(1.0, sum(shares) / len(shares)))))
            rows.append((1.0, 1.0))
            if len(rows) > 2:
                cover[(lay, d)] = rows
    return farenv, cover


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--write", default=None, help="captable to append the FARENV / FARCOVER blocks to")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--mesh", type=float, default=0.08); ap.add_argument("--diel-mesh", type=float, default=0.3)
    ap.add_argument("--margin", type=float, default=1.0); ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1e-3)
    a = args_ns(ap.parse_args())
    if a.list:
        for lay, sps in far_layers().items():
            print(f"{lay:<5} spacings {sps}  width {G.WIDTHS[lay][0]:g}")
        print(f"{len(CASES)} cases, {2 * len(CASES)} solves"); sys.exit()
    res = load(a.out)
    if a.summary or a.write:
        farenv, cover = tables(res, a)
        if a.summary:
            pu = per_um(res, a)
            print(f"solved {len(pu)} of {len(CASES)} cases")
            for (lay, side, d), rows in sorted(farenv.items()):
                print(f"  {lay:<5} {side:<5} depth {d}: " + "   ".join(f"s {s:g}: {f:.3f}" for s, f in rows))
            for (lay, d), rows in sorted(cover.items()):
                print(f"  {lay:<5} cover below depth {d}: " + "   ".join(f"{c:g}: {f:.3f}" for c, f in rows))
            for lay, sps in far_layers().items():     # where the field goes: to the plane, per wire
                for d in DEPTHS_BELOW:
                    v = pu.get(f"{lay}/s{sps[0]:g}/BELOW{d}")
                    if v:
                        print(f"  {lay:<5} s {sps[0]:g} plane {d} below: each wire -> plane {v['env']:.4f} fF/um")
        else:
            L = ["", "# Far rows and the metal under / over the gap (Far_Env_Study.py): per-um with a full plane DEPTH",
                 "# layers below / above, over per-um with nothing (FARENV); how the effect grows with cover (FARCOVER)."]
            for (lay, side, d), rows in sorted(farenv.items()):
                L.append(f"FARENV {lay} SIDE {side} DEPTH {d}")
                L += [f"  {s:<6g} {f:.6f}" for s, f in rows]
                L.append("END")
            for (lay, d), rows in sorted(cover.items()):
                L.append(f"FARCOVER {lay} SIDE BELOW DEPTH {d}")
                L += [f"  {c:<6g} {f:.6f}" for c, f in rows]
                L.append("END")
            open(a.write, "a").write("\n".join(L) + "\n")
            print(f"appended {len(farenv)} FARENV and {len(cover)} FARCOVER blocks to {a.write}")
        sys.exit()
    tasks = [(cid, c, L, a) for cid, c in CASES.items() for L in G.lengths(a, c) if key(cid, c, L, a) not in res]
    tasks = G.Stack.pending(tasks, lambda t: t[0])
    tasks.sort(key=lambda t: t[2], reverse=True)
    print(f"{len(CASES)} cases, {len(tasks)} solves to run, {a.jobs} at a time -> {a.out}", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        futs = [ex.submit(run_one, tk) for tk in tasks]
        for n, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            with open(a.out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
            print(f"  [{n}/{len(tasks)}] {r['case']:<30} L={r['L']:.1f}  C_AB={r['AB']:.5f} fF  {r['sec']:.0f} s"
                  f"   ({time.time() - t0:.0f} s elapsed)", flush=True)