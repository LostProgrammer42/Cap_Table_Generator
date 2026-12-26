#!/usr/bin/env python3
"""How often do the awkward neighbour situations happen in real layouts?  No solves: geometry only.

For every CapBench window (CAP3D, the geometry RWCap solved), finds
  crossings   a wire on one layer crossing a wire of ANOTHER net on the next layer up, at right angles
  parallel    wires of different nets on adjacent layers running the same direction, side by side or overlapping
              (lateral edge gap <= --par-reach), weighted by the length they run together
  skip-layer  crossings two layers apart, and whether the layer between is empty around the crossing
and for each wire of each crossing / run, on BOTH sides, on the wire's own layer:
  gap1 = edge gap to the nearest neighbouring metal (any net); "open" if there is none in the window
  gap2 = gap from that neighbour to the next one behind it; "open" if none ("lone neighbour")
Beyond the window edge counts as empty -- RWCap solved each window on its own, so for CapBench it is.

    python3 gap_stats.py --dir ~/PEX_Tool/Capbench/small --jobs 12          # -> gap_stats.csv + summary
    python3 gap_stats.py --summary                                           # summary of an existing csv
    python3 gap_stats.py --dir ... --limit 50                                # quick look
"""
import argparse, csv, math, os, sys, time
import concurrent.futures as cf

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fc_cap3d as F
import captable_gen as G

LAYERS, ORDER = G.LAYERS, G.ORDER
EPS = 1e-6
NEAR = 0.3          # crossings: neighbours count if they overlap the crossing +- NEAR along the wire
OPEN = math.inf


def layer_of(lo, hi):
    for name in ORDER:
        L = LAYERS[name]
        if abs(lo[2] - L["z"]) < 1e-3 and abs(hi[2] - (L["z"] + L["t"])) < 1e-3:
            return name
    return None                                         # vias, contacts, substrate


def merge(rects):
    """merge collinear touching/overlapping rectangles of one net on one layer (x1, y1, x2, y2)"""
    rs = [list(r) for r in rects]
    changed = True
    while changed:
        changed = False
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                a, b = rs[i], rs[j]
                same_y = abs(a[1] - b[1]) < EPS and abs(a[3] - b[3]) < EPS and a[0] <= b[2] + EPS and b[0] <= a[2] + EPS
                same_x = abs(a[0] - b[0]) < EPS and abs(a[2] - b[2]) < EPS and a[1] <= b[3] + EPS and b[1] <= a[3] + EPS
                inside = (a[0] <= b[0] + EPS and a[1] <= b[1] + EPS and b[2] <= a[2] + EPS and b[3] <= a[3] + EPS)
                if same_y or same_x or inside:
                    rs[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del rs[j]; changed = True; break
            if changed:
                break
    return [tuple(r) for r in rs]


def orient(r):
    dx, dy = r[2] - r[0], r[3] - r[1]
    if dx >= 1.5 * dy:
        return "x"
    if dy >= 1.5 * dx:
        return "y"
    return "pad"


def side_gaps(w, along, lo_u, hi_u, shapes):
    """w = the wire (x1,y1,x2,y2) running along `along`; neighbours on its layer overlapping [lo_u, hi_u] along it.
    Returns [(gap1, gap2) on the + side, (gap1, gap2) on the - side]."""
    if along == "x":
        u, v1, v2 = (0, 2), w[1], w[3]               # along coordinate indices, across extent
        cand = [(s[1], s[3]) for s in shapes if s is not w and s[0] < hi_u - EPS and s[2] > lo_u + EPS]
    else:
        u, v1, v2 = (1, 3), w[0], w[2]
        cand = [(s[0], s[2]) for s in shapes if s is not w and s[1] < hi_u - EPS and s[3] > lo_u + EPS]
    out = []
    # + side
    up = sorted(c for c in cand if c[0] >= v2 - EPS and c[0] - v2 > EPS)
    if up:
        g1 = up[0][0] - v2
        edge = max(c[1] for c in up if c[0] <= up[0][1] + EPS)       # far edge of the first neighbour (incl. abutting)
        beh = [c[0] - edge for c in up if c[0] > edge + EPS]
        out.append((g1, min(beh) if beh else OPEN))
    else:
        out.append((OPEN, OPEN))
    dn = sorted((c for c in cand if c[1] <= v1 + EPS and v1 - c[1] > EPS), key=lambda c: -c[1])
    if dn:
        g1 = v1 - dn[0][1]
        edge = min(c[0] for c in dn if c[1] >= dn[0][0] - EPS)
        beh = [edge - c[1] for c in dn if c[1] < edge - EPS]
        out.append((g1, min(beh) if beh else OPEN))
    else:
        out.append((OPEN, OPEN))
    return out


def window_rows(path, par_reach):
    _, _, conds = F.parse_cap3d(path)
    win = os.path.splitext(os.path.basename(path))[0]
    per = {L: [] for L in ORDER}                       # layer -> [(rect, net)]
    for net, boxes in conds.items():
        if net.upper() == "GROUND":
            continue
        by = {}
        for lo, hi in boxes:
            L = layer_of(lo, hi)
            if L:
                by.setdefault(L, []).append((lo[0], lo[1], hi[0], hi[1]))
        for L, rs in by.items():
            per[L] += [(r, net) for r in merge(rs)]
    shapes = {L: [r for r, _ in per[L]] for L in ORDER}
    rows = []

    def gaps4(ra, oa, ua, rb, ob, ub, La, Lb):
        ga = side_gaps(ra, oa, ua[0], ua[1], shapes[La])
        gb = side_gaps(rb, ob, ub[0], ub[1], shapes[Lb])
        return [g if g == OPEN else round(g, 4) for pair in ga + gb for g in pair]

    for i in range(len(ORDER) - 1):
        La, Lb = ORDER[i], ORDER[i + 1]
        for ra, na in per[La]:
            oa = orient(ra)
            for rb, nb in per[Lb]:
                if na == nb:
                    continue
                ox1, oy1, ox2, oy2 = max(ra[0], rb[0]), max(ra[1], rb[1]), min(ra[2], rb[2]), min(ra[3], rb[3])
                ob = orient(rb)
                wa = ra[3] - ra[1] if oa == "x" else ra[2] - ra[0]
                wb = rb[3] - rb[1] if ob == "x" else rb[2] - rb[0]
                if ox2 - ox1 > EPS and oy2 - oy1 > EPS and {oa, ob} == {"x", "y"}:
                    # crossing: neighbours of A near the crossing along A, of B along B
                    ua = (ox1 - NEAR, ox2 + NEAR) if oa == "x" else (oy1 - NEAR, oy2 + NEAR)
                    ub = (ox1 - NEAR, ox2 + NEAR) if ob == "x" else (oy1 - NEAR, oy2 + NEAR)
                    rows.append([win, "cross", f"{La}-{Lb}", round(wa, 4), round(wb, 4), 1.0, 0.0]
                                + gaps4(ra, oa, ua, rb, ob, ub, La, Lb))
                elif oa == ob and oa in ("x", "y"):
                    k = 0 if oa == "x" else 1                 # along index
                    run = min(ra[k + 2], rb[k + 2]) - max(ra[k], rb[k])
                    if run <= EPS:
                        continue
                    j = 1 - k
                    lat = max(ra[j], rb[j]) - min(ra[j + 2], rb[j + 2])   # edge gap across (<0 = overlap)
                    if lat > par_reach:
                        continue
                    u = (max(ra[k], rb[k]), min(ra[k + 2], rb[k + 2]))
                    rows.append([win, "par", f"{La}-{Lb}", round(wa, 4), round(wb, 4), round(run, 4), round(lat, 4)]
                                + gaps4(ra, oa, u, rb, ob, u, La, Lb))
                elif ox2 - ox1 > EPS and oy2 - oy1 > EPS:
                    rows.append([win, "padover", f"{La}-{Lb}", round(wa, 4), round(wb, 4), 1.0, 0.0] + [""] * 8)
    for i in range(len(ORDER) - 2):                    # crossings two layers apart
        La, Lm, Lb = ORDER[i], ORDER[i + 1], ORDER[i + 2]
        for ra, na in per[La]:
            oa = orient(ra)
            for rb, nb in per[Lb]:
                if na == nb or {oa, orient(rb)} != {"x", "y"}:
                    continue
                ox1, oy1, ox2, oy2 = max(ra[0], rb[0]), max(ra[1], rb[1]), min(ra[2], rb[2]), min(ra[3], rb[3])
                if ox2 - ox1 > EPS and oy2 - oy1 > EPS:
                    m = NEAR
                    mid = any(s[0] < ox2 + m and s[2] > ox1 - m and s[1] < oy2 + m and s[3] > oy1 - m for s in shapes[Lm])
                    rows.append([win, "skip-mid" if mid else "skip-empty", f"{La}-{Lb}", 0, 0, 1.0, 0.0] + [""] * 8)
    return rows


HEAD = ["window", "kind", "pair", "wA", "wB", "weight", "lat",
        "A+g1", "A+g2", "A-g1", "A-g2", "B+g1", "B+g2", "B-g1", "B-g2"]


# ------------------------------------------------------------------------------------------------ summary
def gbin(g, smin):
    if g == OPEN:
        return "open"
    r = g / smin
    if r <= 1.5:
        return "min"            # minimum spacing (up to 1.5 x)
    if r <= 3.5:
        return "~2x"            # about a 2x-pitch gap (3 x min spacing)
    if r <= 7.5:
        return "~4x"            # about a 4x-pitch gap (7 x min spacing)
    return "far"                # farther than that, but something is there


BINS = ["min", "~2x", "~4x", "far", "open"]


def fnum(x):
    return OPEN if x in ("inf", "") else float(x)


def summary(path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        print("no rows"); return
    nwin = len({r["window"] for r in rows})
    print(f"{path}: {nwin} windows with any inter-layer overlap or nearby run\n")
    for kind, unit in (("cross", "crossings"), ("par", "um of parallel run")):
        sel = [r for r in rows if r["kind"] == kind]
        if not sel:
            continue
        tot = sum(float(r["weight"]) for r in sel)
        print(f"== {kind}: {tot:.0f} {unit}" + (" (weighted by run length)" if kind == "par" else ""))
        pairs = sorted({r["pair"] for r in sel}, key=lambda p: ORDER.index(p.split("-")[0]))
        print("   by layer pair: " + ", ".join(f"{p} {sum(float(r['weight']) for r in sel if r['pair'] == p):.0f}"
                                               for p in pairs))
        # first-gap distribution, per side
        cnt = {b: 0.0 for b in BINS}; n = 0.0
        lone = 0.0; nearside = 0.0
        sides_open = {k: 0.0 for k in range(5)}
        lone_any = 0.0
        for r in sel:
            wgt = float(r["weight"])
            La, Lb = r["pair"].split("-")
            nopen = 0; has_lone = False
            for side, L in (("A+", La), ("A-", La), ("B+", Lb), ("B-", Lb)):
                s = LAYERS[L]["s"]
                g1, g2 = fnum(r[side + "g1"]), fnum(r[side + "g2"])
                b = gbin(g1, s); cnt[b] += wgt; n += wgt
                nopen += b == "open"
                if b == "min":
                    nearside += wgt
                    if g2 == OPEN or g2 / s > 7.5:
                        lone += wgt; has_lone = True
            sides_open[nopen] += wgt
            lone_any += wgt * has_lone
        print("   nearest gap, per side (share of all sides):   "
              + "   ".join(f"{b} {100 * cnt[b] / n:4.1f}%" for b in BINS))
        print(f"   lone neighbour (min-spacing neighbour with nothing within ~4x behind it): "
              f"{100 * lone / max(nearside, 1e-12):.1f}% of min-spacing sides")
        print("   open sides per " + ("crossing" if kind == "cross" else "run") + ":   "
              + "   ".join(f"{k}: {100 * sides_open[k] / tot:4.1f}%" for k in range(5)))
        print(f"   with at least one lone-neighbour side: {100 * lone_any / tot:.1f}%")
        allmin = sum(float(r["weight"]) for r in sel if all(gbin(fnum(r[s + 'g1']), LAYERS[r['pair'].split('-')[0 if s[0] == 'A' else 1]]['s']) == 'min' for s in ('A+', 'A-', 'B+', 'B-')))
        print(f"   all four sides at min spacing (the densest table point): {100 * allmin / tot:.1f}%")
        wmin = sum(float(r["weight"]) for r in sel
                   if float(r["wA"]) <= 1.2 * LAYERS[r["pair"].split("-")[0]]["w"] and float(r["wB"]) <= 1.2 * LAYERS[r["pair"].split("-")[1]]["w"])
        print(f"   both wires at minimum width (<= 1.2x): {100 * wmin / tot:.1f}%")
        if kind == "par":
            ov = sum(float(r["weight"]) for r in sel if float(r["lat"]) < 0)
            print(f"   overlapping (pex counts something today): {100 * ov / tot:.1f}%   side by side, no overlap (pex: 0): "
                  f"{100 * (1 - ov / tot):.1f}%")
        print()
    pad = [r for r in rows if r["kind"] == "padover"]
    if pad:
        print(f"== pads (square shapes, e.g. via landings) over another net's shape on the next layer: {len(pad)}  "
              f"(not in the crossing / parallel tables)\n")
    sk = [r for r in rows if r["kind"].startswith("skip")]
    if sk:
        e = sum(r["kind"] == "skip-empty" for r in sk)
        print(f"== crossings two layers apart: {len(sk)};  middle layer empty within {NEAR} um: {e} "
              f"({100 * e / len(sk):.1f}%) -- these couple; pex gives 0")
        for p in sorted({r["pair"] for r in sk}, key=lambda p: ORDER.index(p.split("-")[0])):
            s2 = [r for r in sk if r["pair"] == p]
            print(f"   {p}: {len(s2)}, empty middle {sum(r['kind'] == 'skip-empty' for r in s2)}")


def run_one(task):
    path, reach = task
    try:
        return window_rows(path, reach), None
    except Exception as e:                     # noqa: BLE001
        return [], f"{os.path.basename(path)}: {e}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", help="a CapBench split folder (with cap3d/), e.g. ~/PEX_Tool/Capbench/small")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--par-reach", type=float, default=1.0, help="parallel runs: max lateral edge gap (um)")
    ap.add_argument("--out", default=os.path.join(HERE, "gap_stats.csv"))
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary(a.out); sys.exit()
    if not a.dir:
        ap.error("--dir is required (or --summary)")
    d = os.path.join(os.path.expanduser(a.dir), "cap3d")
    files = sorted((os.path.join(d, f) for f in os.listdir(d) if f.endswith(".cap3d")),
                   key=lambda p: (len(p), p))
    if a.limit:
        files = files[:a.limit]
    t0 = time.time(); n = 0; errs = []
    with open(a.out, "w", newline="") as fo, cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        wr = csv.writer(fo); wr.writerow(HEAD)
        for rows, err in ex.map(run_one, [(f, a.par_reach) for f in files], chunksize=8):
            n += 1
            if err:
                errs.append(err)
            wr.writerows(rows)
            if n % 100 == 0:
                print(f"  {n}/{len(files)} windows  ({time.time() - t0:.0f} s)", flush=True)
    print(f"{n} windows in {time.time() - t0:.0f} s -> {a.out}" + (f"; {len(errs)} failed, e.g. {errs[0]}" if errs else ""))
    summary(a.out)