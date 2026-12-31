#!/usr/bin/env python3
"""Ground model v3: fit the shielding factor S on the two FastCap2 studies and write pex's GROUND_V3_FILE.

    python3 Ground_V3_Fit.py                 # fit, print the held-out (5-fold) errors per layer
    python3 Ground_V3_Fit.py --write ../../SAM_PEX/Tables/Ground_V3_Capbench.cfg
    python3 Ground_V3_Fit.py --big-box --write ...   # CS, CC from Ground_Iso_Big.py (big substrate plate; Dec 31, Sky130 tables)

Inputs (this folder): Ground_Density_Study.jsonl, Ground_Gap_Study.jsonl (+ the two study scripts, which rebuild
each case's geometry from its seed), Captable_Gen.py.  Features: Ground_Shape.py (same definitions as GroundV3.cpp).
  iso   = CA*area + CS*outline + CC*convex corners; CA = eps0 / sum(dz/eps) (parallel plate, not fitted), CS and CC
          from the density study's isolated wires (L = 1 and 3 um), or with --big-box from Ground_Iso_Big.py's (same wires, big plate)
  log S = c . (1, rs, rs^2, rb, rb^2, ra, ra^2, rs*rb, rs*ra, rb*ra, g, g*rs, g*rb, g*ra),  g = log(clamp(gap, 1, 6)),
          least squares per layer over both studies.  met4 / met5: met3's S, CS, CC with their own CA.
Nothing here uses real windows or RWCap.
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import Captable_Gen as G
import Ground_Shape as GS
import Ground_Density_Study as D
import Ground_Gap_Study as GG

ORDER = G.ORDER
FIT = G.STACK.GROUND_LAYERS                # stack file GROUND_LAYERS (CapBench: li1 .. met3)
BORROW = G.STACK.GROUND_BORROW             # the other layers: whose S / CS / CC they reuse (CapBench: met4, met5 <- met3)
CAPCOV, GAPMIN, GAPMAX = 0.6, 1.0, 6.0


def borrow_note():
    """'; met4/met5 reuse met3's' -- the layers without their own ground studies and where theirs come from"""
    by = {}
    for lay in ORDER:
        if lay in BORROW:
            by.setdefault(BORROW[lay], []).append(lay)
    return "".join(f"; {'/'.join(v)} reuse {k}'s" for k, v in by.items())


def inv_d(zb):
    s, z0 = 0.0, G.SUB_Z[1]
    for _, eps, zt in G.MEDIA:
        if zt <= z0:
            continue
        z1 = min(zt, zb)
        if z1 > z0:
            s += (z1 - z0) / eps; z0 = z1
        if z0 >= zb:
            break
    return s


FEATURES = "SQRT"   # Dec 28: sqrt of the coverages (S falls steeply at low coverage on the real Sky130 stack; with the plain
                    # coverages the sparse cases missed by ~0.2 in S); "LINEAR" = the earlier form (CapBench tables)


def X(r):
    rs, rb, ra = min(r["rs"], CAPCOV), min(r["rb"], CAPCOV), min(r["ra"], CAPCOV)
    g = np.log(min(GAPMAX, max(GAPMIN, r["gap"])))
    if FEATURES == "SQRT":
        a, b, c = np.sqrt(rs), np.sqrt(rb), np.sqrt(ra)
        return [1, a, rs, b, rb, c, ra, a * b, a * c, b * c, g, g * a, g * b, g * c]
    return [1, rs, rs * rs, rb, rb * rb, ra, ra * ra, rs * rb, rs * ra, rb * ra, g, g * rs, g * rb, g * ra]


def fit(R):
    """least squares on log S, held to S = 1 for the isolated wire (Dec 28: unanchored, the Sky130 fit gave an isolated
    wire S ~ 0.55-0.69, ~35% too little ground, as the studies had nothing between isolated and rs = 0.2)"""
    A = np.array([X(r) for r in R]); y = np.log([r["S"] for r in R])
    iso = [r for r in R if r["rs"] == r["rb"] == r["ra"] == 0]
    if not iso:
        return np.linalg.lstsq(A, y, rcond=None)[0]
    x0 = np.array(X(iso[0]))                     # c . x0 = 0: the intercept follows from the other coefficients
    ck = np.linalg.lstsq(A[:, 1:] - x0[1:], y, rcond=None)[0]
    return np.concatenate([[-(ck @ x0[1:])], ck])


def pred(c, r):
    return min(1.0, float(np.exp(np.dot(c, X(r)))))


BIG_BOX = False     # --big-box
BIG = {}            # (layer, L) -> sub of the isolated wire with a big plate (Ground_Iso_Big.jsonl)


def rows():
    d = [json.loads(l) for l in open(G.Stack.result_path("Ground_Density_Study.jsonl", HERE)) if l.strip()]
    g = [json.loads(l) for l in open(G.Stack.result_path("Ground_Gap_Study.jsonl", HERE)) if l.strip()]
    isoc = {(r["layer"], r["len"]): r["sub"] for r in d if r["rs"] == r["rb"] == r["ra"] == 0}
    out = []
    for src, R in (("density", d), ("gap", g)):
        for r in R:
            c = {k: r[k] for k in ("layer", "len", "rs", "rb", "ra", "seed")}
            if src == "gap":
                c.update(gap=r["gap"], sides=r["sides"])
            t, env, half = (D if src == "density" else GG).case_geometry(c)
            lay = r["layer"]; i = ORDER.index(lay)
            h, s = G.LAYERS[lay]["z"] - G.SUB_Z[1], G.LAYERS[lay]["s"]
            f = GS.features([t], env.get(lay, []), env.get(ORDER[i - 1], []) if i > 0 else [], env.get(ORDER[i + 1], []), h, s)
            S = r["sub"] / isoc[(lay, r["len"])]
            if S > 0:
                out.append(dict(src=src, lay=lay, S=S, **f))
    return out, isoc


def iso_terms(isoc, lay):
    w = G.LAYERS[lay]["w"]
    cA = 8.854e-3 / inv_d(G.LAYERS[lay]["z"])
    a = (isoc[(lay, 3.0)] - isoc[(lay, 1.0)]) / 2.0          # g(L) = a L + e
    e = isoc[(lay, 1.0)] - a
    if BIG_BOX:         # Dec 31: the isolated wires solved with a big plate (Ground_Iso_Big.py); S stays on the studies' own box
        a = (BIG[(lay, 3.0)] - BIG[(lay, 1.0)]) / 2.0
        e = BIG[(lay, 1.0)] - a
    cS = (a - cA * w) / 2.0                                  # a = cA w + 2 cS,  e = 2 cS w + 4 cC
    cC = (e - 2 * cS * w) / 4.0
    return cA, cS, cC


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", metavar="CFG")
    ap.add_argument("--big-box", action="store_true",
                    help="CS and CC from the isolated wires solved with a big substrate plate (Ground_Iso_Big.py, Results/<stack>/"
                         "Ground_Iso_Big.jsonl) instead of the density study's isolated wires, whose plate is too small (field past its edge is "
                         "lost: isolated ground 3-8%% low on Sky130).  S is still fitted on the studies.")
    a = ap.parse_args()
    if a.big_box:
        import Ground_Iso_Big
        BIG_BOX, BIG = True, Ground_Iso_Big.load(G.Stack.result_path("Ground_Iso_Big.jsonl", HERE))
    R, isoc = rows()
    C = {}
    for lay in FIT:
        Rl = [r for r in R if r["lay"] == lay]
        C[lay] = fit(Rl)
        idx = np.arange(len(Rl)); np.random.default_rng(0).shuffle(idx); err = []
        for k in range(5):
            te = set(idx[k::5]); c = fit([Rl[i] for i in idx if i not in te])
            err += [abs(pred(c, Rl[i]) / Rl[i]["S"] - 1) for i in te]
        print(f"{lay}: {len(Rl)} cases, held-out error median {100 * np.median(err):.0f}%, p80 {100 * np.percentile(err, 80):.0f}%")
    if a.write:
        L = ["# Ground (substrate) capacitance, model v3 (Cap_Table_Generator/Ground/Ground_V3_Fit.py --write).  Read by pex: GROUND_V3_FILE",
             "# with GROUND_MODEL V3.  Per connected piece of a net on a layer (exact on its rectangles):",
             "#   ground = (CA*area + CS*outline + CC*convex corners) * S",
             ("#   S = min(1, exp(c . x)),  x = 1, qs, rs, qb, rb, qa, ra, qs*qb, qs*qa, qb*qa, g, g*qs, g*qb, g*qa   (q = sqrt(r);"
              " FEATURES SQRT)" if FEATURES == "SQRT" else
              "#   S = min(1, exp(c . x)),  x = 1, rs, rs^2, rb, rb^2, ra, ra^2, rs*rb, rs*ra, rb*ra, g, g*rs, g*rb, g*ra"),
             "#   footprint F = the piece's rectangles each grown by H (height above the substrate) on all sides",
             "#   rs = other same-layer metal in F outside the piece / area(F minus piece); rb = metal of ALL lower layers in F",
             "#   / area(F); ra = metal of the layer just above in F / area(F); all three capped at CAPCOV",
             "#   g = log(min(GAPMAX, max(GAPMIN, gap))), gap = mean over the outline of the distance to the nearest other",
             "#   same-layer rectangle (capped at H), / MINSP, outline sampled every DS um",
             f"# Fitted on FastCap2 studies only (Ground_Density_Study + Ground_Gap_Study, {len(R)} cases; S = 1 for an isolated wire)" + borrow_note() + ("\n# --big-box: CS and CC from the isolated wires solved with the substrate plate at half 24 um (Ground_Iso_Big.py); the studies' own plate"
                "\n# loses the field past its edge (isolated ground 3-8% low).  S from the studies as before." if BIG_BOX else ""),
             "# S and side/corner terms with their own parallel-plate area term (not studied).", "", f"DS {GS.DS:g}", ""]
        for lay in G.LAYERS:
            src = lay if lay in C else BORROW[lay]
            cA = 8.854e-3 / inv_d(G.LAYERS[lay]["z"]); _, cS, cC = iso_terms(isoc, src)
            L += [f"GROUNDV3 {lay}" + ("" if src == lay else f"   # S, CS, CC from {src}"),
                  f"H {G.LAYERS[lay]['z'] - G.SUB_Z[1]:.6f}", f"MINSP {G.LAYERS[lay]['s']:g}",
                  f"CA {cA:.8f}", f"CS {cS:.8f}", f"CC {cC:.8f}",
                  "COEF " + " ".join(f"{x:.10g}" for x in C[src]), f"FEATURES {FEATURES}", f"CAPCOV {CAPCOV:g}", f"GAPMIN {GAPMIN:g}",
                  f"GAPMAX {GAPMAX:g}", "END", ""]
        open(a.write, "w").write("\n".join(L))
        print("wrote", a.write)