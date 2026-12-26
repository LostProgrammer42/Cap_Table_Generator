#!/usr/bin/env python3
"""Ground step 2: the cut-out ladder.  For ~20 real nets from CapBench windows, the net's capacitance to the substrate
is solved in FastCap2 with its surroundings added back one group at a time:

    stage 1  the net alone
    stage 2  + all other metal on the layers the net uses              (side neighbours)
    stage 3  + all other metal on layers up to the net's highest layer (metal below)
    stage 4  + everything                                              (metal above too = the full window)

Every stage is solved like the realistic case of step 1 (Ground_Plate_Study.py --mirror, plate +10 um): the stage's
geometry (net + the metal kept) is surrounded by 8 mirror copies of itself (one conductor OUTSIDE) over a substrate
plate 10 um larger than the window.  Stage 4 is therefore the step-1 reference itself (checked against
Ground_Plate_Study.jsonl).  All other metal inside the window is one conductor (REST): with REST and OUTSIDE held at 0 V
the net's substrate capacitance -C[net, GROUND] is the same as with every net separate, so each solve has only
4 conductors.

With --pex and --tech, pex (ground model ON) runs on the same stage geometry (written as pex DEF: the net, the other
nets under their own names, the mirror copies as net OUTSIDE) and its ground value for the net is stored next to
FastCap2's.  That shows at which stage pex's ground model goes wrong.

    python3 Ground_Ladder_Study.py --dir capbench/small --ref Ground_Plate_Study.jsonl --list
    python3 Ground_Ladder_Study.py --dir capbench/small --ref Ground_Plate_Study.jsonl --jobs 3 \\
            --pex ../../SAM_PEX/pex --tech ../../SAM_PEX/Tables/Tech_Capbench.cfg
    python3 Ground_Ladder_Study.py --dir capbench/small --ref Ground_Plate_Study.jsonl --summary

Results: Ground_Ladder_Study.jsonl (one line per net and stage).
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, json, os, subprocess, sys, tempfile, time
import concurrent.futures as cf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import Fc_Cap3d as F
import Ground_Plate_Study as P
import Captable_Gen as G

OUT = os.path.join(HERE, "Ground_Ladder_Study.jsonl")
PLATE = 10.0
ORDER = ["li1", "met1", "met2", "met3", "met4", "met5"]
STAGES = {1: "net alone", 2: "+ same-layer metal", 3: "+ metal below", 4: "+ metal above (full window)"}


def layers_of(box):
    """metal layers whose height range the box overlaps"""
    lo, hi = box[0], box[1]
    return [L for L in ORDER if L in G.LAYERS and lo[2] < G.LAYERS[L]["z"] + G.LAYERS[L]["t"] - 1e-6
            and hi[2] > G.LAYERS[L]["z"] + 1e-6]


def metal_layer(box):
    """the metal layer a box IS (z range inside one layer), else None (via, contact, other)"""
    lo, hi = box[0], box[1]
    for L in ORDER:
        z, t = G.LAYERS[L]["z"], G.LAYERS[L]["t"]
        if lo[2] >= z - 0.02 and hi[2] <= z + t + 0.02:
            return L
    return None


def net_info(boxes):
    ls = sorted({L for b in boxes for L in layers_of(b)}, key=ORDER.index)
    return ls, (G.LAYERS[ls[-1]]["z"] + G.LAYERS[ls[-1]]["t"]) if ls else 0.0


def stage_rest(conds, net, stage):
    ls, ztop = net_info(conds[net])
    rest = []
    if stage == 1:
        return rest
    for n, bs in conds.items():
        if n in (net, "GROUND"):
            continue
        for b in bs:
            if stage == 2 and not set(layers_of(b)) & set(ls):
                continue
            if stage == 3 and b[0][2] >= ztop - 1e-6:
                continue
            rest.append((n, b))
    return rest


def category(name, conds):
    if name in ("VDD", "VSS"):
        return "supply"
    if name.startswith("Net."):
        return "cell-internal"
    ls, _ = net_info(conds[name])
    return "routed, top met3+" if ls and ORDER.index(ls[-1]) >= ORDER.index("met3") else "routed, li1-met2"


def load_ref(path):
    ref = {}
    for l in open(path):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("mirror") and abs(r["plate_margin"] - PLATE) < 1e-9:
            C = np.array(r["C"]); g = r["names"].index("GROUND")
            for i, n in enumerate(r["names"]):
                if n != "GROUND":
                    ref[(r["window"], n)] = float(-C[i][g])
    return ref


def pick(a, ref):
    """about 20 nets spread over windows and kinds: per kind, evenly spaced through the windows"""
    want = {"cell-internal": 5, "supply": 3, "routed, li1-met2": 6, "routed, top met3+": 6}
    cands = {k: [] for k in want}
    for (w, n), v in sorted(ref.items(), key=lambda x: (int(x[0][0][1:]), x[0][1])):
        if v < 1e-4 or not os.path.exists(os.path.join(a.dir, "cap3d", w + ".cap3d")):
            continue
        (w1, w2), media, conds = F.parse_cap3d(os.path.join(a.dir, "cap3d", w + ".cap3d"))
        if n not in conds:
            continue
        cands[category(n, conds)].append((w, n))
    out = []
    for k, m in want.items():
        c = cands[k]
        idx = np.linspace(0, len(c) - 1, min(m, len(c))).round().astype(int) if c else []
        out += [c[i] for i in sorted(set(idx))]
    return out


def solve(task):
    w, net, stage, a = task
    import fastcap2 as fc
    t0 = time.time()
    (w1, w2), media, conds = F.parse_cap3d(os.path.join(a.dir, "cap3d", w + ".cap3d"))
    (glo, ghi) = conds["GROUND"][0]
    rest = stage_rest(conds, net, stage)
    kept = {net: conds[net]}
    for n, b in rest:
        kept.setdefault(n, []).append(b)
    C = {net: conds[net]}
    if rest:
        C["REST"] = [b for _, b in rest]
    C["OUTSIDE"] = P.mirror_tiles(kept, w1, w2, a.mirror_mesh)
    C["GROUND"] = [(glo, ghi)] + [([r[0], r[1], glo[2]], [r[2], r[3], ghi[2]], md)
                                  for r, md in P.rings((glo[0], glo[1]), (ghi[0], ghi[1]), PLATE)]
    p, names, npan = F.build_geometry((w1, w2), media, C, a, f"{w}/{net}/s{stage}")
    allboxes = [(bx[0], bx[1]) for bs in C.values() for bx in bs]
    inner = ((w1[0] - a.margin, w1[1] - a.margin), (w2[0] + a.margin, w2[1] + a.margin))
    grow = PLATE + 1.0 - a.margin
    cx, cy = (w1[0] + w2[0]) / 2, (w1[1] + w2[1]) / 2
    for k, z in enumerate([zt for _, _, zt in media[:-1]]):
        eb, ea = media[k][1], media[k + 1][1]
        if abs(eb - ea) < 1e-12:
            continue
        s = fc.Surface(); s.name = f"dielX{k}"
        holes = [(lo[0], lo[1], hi[0], hi[1]) for lo, hi in allboxes if lo[2] - F.EPS <= z <= hi[2] + F.EPS]
        for r, md in P.rings(inner[0], inner[1], grow):
            for rr in F.rect_minus(r, holes):
                p0, p1, p2 = F.face_corners(2, z, rr)
                s.add_meshed_quad(p0, p1, p2, max_dim=max(md, a.diel_mesh))
                npan["diel"] += 1
        p.add(s, kind=fc.Problem.DIELEC, inside_perm=eb, outside_perm=ea, r=(cx, cy, z - 0.5), ref_point_inside=True)
    M = np.array(p.solve()) * 1e-6 * 1e15
    fn = [x.split("%")[0] for x in p.conductors()]
    i, g = fn.index(net), fn.index("GROUND")
    row = dict(window=w, net=net, stage=stage, sub=float(-M[i][g]), self=float(M[i][i]),
               to_rest=float(-M[i][fn.index("REST")]) if "REST" in fn else 0.0,
               to_outside=float(-M[i][fn.index("OUTSIDE")]), n_rest=len(rest), rects=npan,
               mesh=a.mesh, diel_mesh=a.diel_mesh, mirror_mesh=a.mirror_mesh, sec=time.time() - t0)
    if a.pex:
        row["pex_ground"] = run_pex(a, w1, w2, net, kept, C["OUTSIDE"])
    return row


def run_pex(a, w1, w2, net, kept, outside):
    """pex (ground ON) on the stage geometry; returns its ground value for the net (fF)"""
    D = 10000
    i = lambda v: int(round(v * D))
    T = (w2[0] - w1[0], w2[1] - w1[1])
    nets = dict(kept); nets["OUTSIDE"] = [(b[0], b[1]) for b in outside]
    with tempfile.TemporaryDirectory() as td:
        df, sx = os.path.join(td, "s.def"), os.path.join(td, "s.sampex")
        with open(df, "w") as f:
            f.write(f"VERSION 5.7 ;\nDIVIDERCHAR \"/\" ;\nBUSBITCHARS \"[]\" ;\nDESIGN ladder ;\nUNITS DISTANCE MICRONS {D} ;\n"
                    f"DIEAREA ( {i(w1[0] - T[0])} {i(w1[1] - T[1])} ) ( {i(w2[0] + T[0])} {i(w2[1] + T[1])} ) ;\n\n")
            body = []
            for n, bs in nets.items():
                segs = []
                for b in bs:
                    L = metal_layer(b)
                    if L is None:
                        continue
                    (x1, y1, _), (x2, y2, _) = b[0], b[1]
                    if x2 - x1 >= y2 - y1:
                        segs.append(f"{L} {i(y2 - y1)} ( {i(x1)} {i((y1 + y2) / 2)} ) ( {i(x2)} {i((y1 + y2) / 2)} )")
                    else:
                        segs.append(f"{L} {i(x2 - x1)} ( {i((x1 + x2) / 2)} {i(y1)} ) ( {i((x1 + x2) / 2)} {i(y2)} )")
                if segs:
                    body.append(f"   - {n}\n      + ROUTED " + "\n      NEW ".join(segs) + " ;\n")
            f.write(f"SPECIALNETS {len(body)} ;\n" + "".join(body) + "END SPECIALNETS\n\nEND DESIGN\n")
        r = subprocess.run([a.pex, df, a.tech, sx, "--ground=on"], capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(sx):
            return None
        s = json.load(open(sx))
        for n in s["nets"]:
            if n["name"] == net:
                return n.get("ground_fF")
    return None


def summary(a, ref):
    rows = [json.loads(l) for l in open(a.out) if l.strip()]
    by = {}
    for r in rows:
        by.setdefault((r["window"], r["net"]), {})[r["stage"]] = r
    P_ = []
    P_.append("Ground ladder: the net's capacitance to the substrate (fF) as its surroundings are added back.")
    P_.append("Every stage: stage geometry + 8 mirror copies of it, plate +10 um.  s4 = full window (= step-1 reference).")
    P_.append("FC = FastCap2, pex = pex ground model v1 on the same geometry.\n")
    P_.append(f"   {'window/net':<38}{'kind':<20}{'layers':<16}" + "".join(f"{'FC s' + str(k):>9}" for k in STAGES)
              + "".join(f"{'pex s' + str(k):>9}" for k in STAGES) + f"{'ref':>9}")
    kinds = {}
    for (w, n), S in sorted(by.items(), key=lambda x: (int(x[0][0][1:]), x[0][1])):
        (w1, w2), media, conds = F.parse_cap3d(os.path.join(a.dir, "cap3d", w + ".cap3d"))
        kind = category(n, conds); ls, _ = net_info(conds[n])
        fcv = [S[k]["sub"] if k in S else np.nan for k in STAGES]
        pxv = [S[k].get("pex_ground") if k in S and S[k].get("pex_ground") is not None else np.nan for k in STAGES]
        P_.append(f"   {(w + '/' + n)[:37]:<38}{kind:<20}{','.join(ls)[:15]:<16}" + "".join(f"{v:9.4f}" for v in fcv)
                  + "".join(f"{v:9.4f}" for v in pxv) + f"{ref.get((w, n), np.nan):9.4f}")
        kinds.setdefault(kind, []).append((fcv, pxv))
    P_.append("\nWhat each step keeps (median per net of s(k)/s(k-1)), FastCap2 vs pex; and pex / FastCap2 at each stage:")
    P_.append(f"   {'kind':<20}{'nets':>5}" + "".join(f"{'s' + str(k) + '/s' + str(k - 1) + ' FC':>11}{'pex':>7}" for k in (2, 3, 4))
              + "".join(f"{'pex/FC s' + str(k):>11}" for k in STAGES))
    allk = [x for v in kinds.values() for x in v]
    for kind, L in list(kinds.items()) + [("all", allk)]:
        line = f"   {kind:<20}{len(L):5d}"
        for k in (2, 3, 4):
            f_ = [x[0][k - 1] / x[0][k - 2] for x in L if x[0][k - 2] > 0 and not np.isnan(x[0][k - 1])]
            p_ = [x[1][k - 1] / x[1][k - 2] for x in L if x[1][k - 2] and x[1][k - 2] > 0 and not np.isnan(x[1][k - 1])]
            line += f"{np.median(f_) if f_ else np.nan:11.3f}{np.median(p_) if p_ else np.nan:7.3f}"
        for k in STAGES:
            q = [x[1][k - 1] / x[0][k - 1] for x in L if x[0][k - 1] > 0 and not np.isnan(x[1][k - 1])]
            line += f"{np.median(q) if q else np.nan:11.3f}"
        P_.append(line)
    chk = [(by[k][4]["sub"], ref[k]) for k in by if 4 in by[k] and k in ref]
    if chk:
        d = [100 * (x / y - 1) for x, y in chk if y > 1e-4]
        P_.append(f"\nCheck: stage 4 vs the step-1 reference (same geometry, nets merged into REST): median {np.median(d):+.2f}%, "
                  f"worst {max(abs(x) for x in d):.2f}% over {len(d)} nets")
    txt = "\n".join(P_)
    open(os.path.splitext(a.out)[0] + "_Summary.txt", "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="CapBench folder with cap3d/")
    ap.add_argument("--ref", default=os.path.join(HERE, "Ground_Plate_Study.jsonl"), help="step-1 results")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--pex", default=None); ap.add_argument("--tech", default=None)
    ap.add_argument("--mesh", type=float, default=0.3)
    ap.add_argument("--diel-mesh", type=float, default=1.0)
    ap.add_argument("--mirror-mesh", type=float, default=0.3)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--nets", type=int, default=0, help="only the first N picked nets (a trial)")
    a = ap.parse_args()
    a.uniform = None
    if a.pex and not a.tech:
        sys.exit("--pex needs --tech")
    ref = load_ref(a.ref)
    if a.summary:
        summary(a, ref); sys.exit()
    nets = pick(a, ref)
    if a.nets:
        nets = nets[:a.nets] if a.nets > 0 else nets
    if a.list:
        for w, n in nets:
            (w1, w2), media, conds = F.parse_cap3d(os.path.join(a.dir, "cap3d", w + ".cap3d"))
            print(f"  {w:6s} {n[:40]:40s} {category(n, conds):20s} {','.join(net_info(conds[n])[0]):20s} ref {ref[(w, n)]:.4f} fF")
        print(f"{len(nets)} nets x {len(STAGES)} stages"); sys.exit()
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            if l.strip():
                r = json.loads(l); done.add((r["window"], r["net"], r["stage"]))
    # dense stages first (fast, and stage 4 checks against step 1), the sparse ones after
    tasks = [(w, n, k, a) for k in (4, 3, 2, 1) for w, n in nets if (w, n, k) not in done]
    print(f"{len(nets)} nets, {len(tasks)} solves to do ({len(done)} already in {a.out}), {a.jobs} at a time", flush=True)
    t0 = time.time()
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        futs = [ex.submit(solve, t) for t in tasks]
        for k, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            with open(a.out, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            px = f"  pex {r['pex_ground']:.4f}" if r.get("pex_ground") is not None else ""
            print(f"  [{k}/{len(tasks)}] {r['window']} {r['net'][:30]} stage {r['stage']}: FC {r['sub']:.4f} fF{px}  "
                  f"({r['sec']:.0f} s, total {time.time() - t0:.0f} s)", flush=True)