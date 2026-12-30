#!/usr/bin/env python3
"""Make a stack file (Stacks/Stack_*.cfg) from an ITF process file, placing the layers the way OpenROAD's field
solver (fsv, Itf.cpp Reader::place) does, so tables built on the stack and fsv's answers describe the same chip.

    python3 Solver_Setup/Itf_To_Stack.py sky130.itf --grid Stacks/Stack_Capbench.cfg --name "Sky130 ITF" \\
            --out Stacks/Stack_Sky130.cfg

Placement (bottom-up, as fsv):
  - the lowest DIELECTRIC is dropped: its top is the ground plane, z = 0
  - a planar DIELECTRIC runs from the current top to (its MEASURED_FROM layer's top, default the current top)
    + THICKNESS
  - a CONDUCTOR sits on the current top (z_bottom) and is THICKNESS tall
  - an IS_CONFORMAL DIELECTRIC wraps its ASSOCIATED_CONDUCTOR, or with none every conductor whose top (with its
    coatings so far) rises above the current planar top: CONFORMAL lines, SW_T on the sides, TW_T on top
  - above the top dielectric: BACKGROUND_ER (default 1, air) -- written as an AIR layer --top-air um thick
Written: DIELECTRIC, SUBSTRATE (a plate just below z = 0), LAYER for every conductor the --grid stack also has (its
minimum width / spacing kept from there, so the study grids still fit), CONFORMAL for those layers, RSHEET (RPSQ) and
CUT_R (VIA RPV), then every study-grid line of the --grid stack as it is (SPACINGS, WIDTHS, HALO, FAR_..., ...).
Conductors the grid stack does not have (DIFF, poly) are left out, with their coatings.
"""
import argparse, os, re, sys

GRID_KEYS = ("HALO", "CAPTABLE_LAYERS", "SPACINGS", "WIDTHS", "FAR_SPACINGS", "FAR_LENGTHS", "FAR_RUNS", "FAR_MESH",
             "FAR_ONLY", "INTERLAYER_PAIRS", "SKIPLAYER_PAIRS", "END_LAYERS", "GROUND_LAYERS", "GROUND_BORROW")


def read_itf(path):
    """[(keyword, name, {field: value})] in file order, and the global settings {key: value}"""
    txt = "\n".join(l.split("$", 1)[0] for l in open(path))
    blocks, glob = [], {}
    pos = 0
    pat = re.compile(r"\b(DIELECTRIC|CONDUCTOR|VIA)\s+(\S+?)\s*\{([^}]*)\}", re.S)
    for m in pat.finditer(txt):
        for g in re.finditer(r"(\w+)\s*=\s*(\S+)", txt[pos:m.start()]):
            glob[g.group(1).upper()] = g.group(2)
        pos = m.end()
        body = m.group(3)
        fields = {}
        for f in re.finditer(r"(\w+)\s*(?:=\s*([^\s=]+))?", body):
            fields[f.group(1).upper()] = f.group(2) if f.group(2) is not None else True
        blocks.append((m.group(1), m.group(2), fields))
    return blocks, glob


def place(blocks):
    """(dielectrics [(name, eps, bottom, top)], conductors {name: dict(z0, z1, rpsq, coats=[...])}, vias {name: rpv})"""
    layers = [b for b in blocks if b[0] in ("DIELECTRIC", "CONDUCTOR")]
    vias = {n: float(f["RPV"]) for k, n, f in blocks if k == "VIA" and "RPV" in f}
    diel, cond, tops = [], {}, {}
    planar = None
    for k, name, f in reversed(layers):
        if planar is None:                         # the lowest layer: dropped, its top is the ground plane
            if k != "DIELECTRIC":
                raise SystemExit(f"the lowest ITF layer {name} is not a DIELECTRIC")
            planar = 0.0; tops[name] = 0.0
            continue
        if k == "CONDUCTOR":
            cond[name] = dict(z0=planar, z1=planar + float(f["THICKNESS"]), rpsq=f.get("RPSQ"), coats=[],
                              wmin=f.get("WMIN"), smin=f.get("SMIN"))
            continue
        eps = float(f["ER"])
        if f.get("IS_CONFORMAL"):
            sw, tw = float(f.get("SW_T", 0)), float(f.get("TW_T", 0))
            assoc = f.get("ASSOCIATED_CONDUCTOR")
            hit = False
            for cn, c in cond.items():
                top = c["z1"] + sum(x[3] for x in c["coats"])
                if (cn == assoc) if assoc else (top > planar + 1e-9):
                    c["coats"].append((name, eps, sw, tw)); hit = True
            if not hit:
                raise SystemExit(f"conformal dielectric {name} wraps no conductor")
            continue
        base = tops[f["MEASURED_FROM"]] if "MEASURED_FROM" in f else planar
        top = base + float(f["THICKNESS"])
        if top <= planar + 1e-12:
            raise SystemExit(f"dielectric {name} has no thickness above the layer below it")
        diel.append((name, eps, planar, top)); tops[name] = top; planar = top
    return diel, cond, vias


def grid_lines(path):
    """the --grid stack's LAYER min width / spacing and its study-grid lines (as written)"""
    mins, keep = {}, []
    for line in open(path):
        f = line.split("#", 1)[0].split()
        if not f:
            continue
        k = f[0].upper()
        if k == "LAYER":
            mins[f[1]] = (f[4], f[5])               # min_spacing, min_width
        elif k in GRID_KEYS:
            keep.append(line.rstrip("\n"))
    return mins, keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("itf")
    ap.add_argument("--grid", required=True, help="stack whose layers / study grids to keep (e.g. Stack_Capbench.cfg)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-air", type=float, default=8.0, help="air above the top dielectric, um (default 8)")
    a = ap.parse_args()
    blocks, glob = read_itf(a.itf)
    diel, cond, vias = place(blocks)
    mins, keep = grid_lines(a.grid)
    bg = float(glob.get("BACKGROUND_ER", 1.0))
    top = diel[-1][3]
    L = [f"# Process stack from {os.path.basename(a.itf)} (Solver_Setup/Itf_To_Stack.py; layers placed as OpenROAD fsv "
         f"places them, z = 0 at the ground plane).",
         f"# Study grids from {os.path.basename(a.grid)}.  All lengths in um.",
         f"NAME {a.name or os.path.splitext(os.path.basename(a.itf))[0]}",
         "# dielectric layers, bottom to top:  name  eps_r  z_top"]
    for name, eps, z0, z1 in diel:
        L.append(f"DIELECTRIC {name:<12} {eps:<6g} {z1:.4f}")
    L.append(f"DIELECTRIC {'AIR':<12} {bg:<6g} {top + a.top_air:.4f}    # BACKGROUND_ER above the stack")
    L.append("# the substrate plate (the ground plane is its top, z = 0):  z_bottom  z_top")
    L.append("SUBSTRATE -0.05 0")
    L.append("# metal layers:  name  z_bottom  thickness  min_spacing  min_width")
    used = [n for n in cond if n in mins]
    used.sort(key=lambda n: cond[n]["z0"])
    missing = [n for n in mins if n not in cond]
    if missing:
        raise SystemExit(f"the grid stack has layers the ITF does not: {', '.join(missing)}")
    for n in used:
        c = cond[n]
        L.append(f"LAYER {n:<6} {c['z0']:.4f}  {c['z1'] - c['z0']:.4f}  {mins[n][0]}  {mins[n][1]}")
    L.append("# conformal coatings (ITF IS_CONFORMAL), innermost first:  layer  name  eps_r  side  top")
    for n in used:
        for name, eps, sw, tw in cond[n]["coats"]:
            L.append(f"CONFORMAL {n:<6} {name:<10} {eps:<5g} {sw:g} {tw:g}")
    L.append("# resistance from the ITF (not calibrated; copied into the tech file)")
    for n in used:
        if cond[n]["rpsq"]:
            L.append(f"RSHEET {n} {cond[n]['rpsq']}")
    for v, r in vias.items():
        L.append(f"CUT_R {v} {r:g}")
    L.append(f"# ---- study grids, as in {os.path.basename(a.grid)} ----")
    L += keep
    open(a.out, "w").write("\n".join(L) + "\n")
    print(f"wrote {a.out}: {len(diel) + 1} dielectric layers, {len(used)} metal layers, "
          f"{sum(len(cond[n]['coats']) for n in used)} coatings")
    for n in used:
        c = cond[n]
        print(f"  {n:<6} z {c['z0']:.4f} .. {c['z1']:.4f}" + "".join(f"  [{x[0]} side {x[2]:g} top {x[3]:g} eps {x[1]:g}]"
                                                                   for x in c["coats"]))


if __name__ == "__main__":
    main()