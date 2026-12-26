"""Thin helpers around FastCap2 (python port):  boxes as conductors, one solve -> Maxwell matrix.

Units: all lengths in micrometres (um).  FastCap works in whatever unit you give it and returns farads for
lengths in metres, so the matrix is scaled by 1e-6 (length unit) and reported in FEMTOfarads.
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import fastcap2 as fc
import numpy as np

EPS0_F_PER_M = 8.8541878128e-12


def box_surface(name, x1, y1, z1, x2, y2, z2, max_dim=None, edge_fraction=0.25):
    """Closed rectangular conductor (6 meshed faces).  max_dim = largest panel size in um.
    edge_fraction refines the panels along every face edge (that is where the charge piles up)."""
    s = fc.Surface()
    s.name = name
    dx, dy, dz = x2 - x1, y2 - y1, z2 - z1
    if max_dim is None:
        max_dim = min(dx, dy, dz) / 2

    def quad(p0, p1, p2):
        s.add_meshed_quad(p0, p1, p2, max_dim=max_dim, edge_fraction=edge_fraction)

    quad((x1, y1, z1), (x2, y1, z1), (x1, y2, z1))   # bottom
    quad((x1, y1, z2), (x2, y1, z2), (x1, y2, z2))   # top
    quad((x1, y1, z1), (x2, y1, z1), (x1, y1, z2))   # y1 side
    quad((x1, y2, z1), (x2, y2, z1), (x1, y2, z2))   # y2 side
    quad((x1, y1, z1), (x1, y2, z1), (x1, y1, z2))   # x1 side
    quad((x2, y1, z1), (x2, y2, z1), (x2, y1, z2))   # x2 side
    return s


def plate_surface(name, x1, y1, x2, y2, z, max_dim, thickness=0.1, edge_fraction=0.25,
                  fine_box=None, coarse_dim=None):
    """Ground plane with its top face at z, built as a closed thin box.  (An open single-sheet quad gave
    erratic couplings in FastCap2 -- orientation of the one-sided panels -- so always use closed bodies.)

    Uniform (default): every face meshed with panels <= max_dim.
    Graded (fine_box=(fx1, fy1, fx2, fy2) given): only the part of the TOP face inside fine_box gets panels
    <= max_dim; the rest of the top face, the bottom and the four sides get panels <= coarse_dim.  The plane's
    charge sits mostly right under the wires, so fine_box = wire footprint grown by about the wire-to-plane distance.
    Neighbouring tiles' panels need not line up: FastCap2 uses one constant charge per panel."""
    if fine_box is None:
        return box_surface(name, x1, y1, z - thickness, x2, y2, z, max_dim=max_dim, edge_fraction=edge_fraction)
    coarse_dim = coarse_dim or 4 * max_dim
    s = fc.Surface()
    s.name = name
    zb = z - thickness
    fx1, fy1 = max(fine_box[0], x1), max(fine_box[1], y1)
    fx2, fy2 = min(fine_box[2], x2), min(fine_box[3], y2)

    def top(ax, ay, bx, by, m):                     # one rectangle of the top face
        if bx - ax > 1e-12 and by - ay > 1e-12:
            s.add_meshed_quad((ax, ay, z), (bx, ay, z), (ax, by, z), max_dim=m, edge_fraction=edge_fraction)

    top(fx1, fy1, fx2, fy2, max_dim)                # fine centre
    top(x1, y1, x2, fy1, coarse_dim)                # coarse ring around it: front, back, left, right
    top(x1, fy2, x2, y2, coarse_dim)
    top(x1, fy1, fx1, fy2, coarse_dim)
    top(fx2, fy1, x2, fy2, coarse_dim)
    for p0, p1, p2 in (((x1, y1, zb), (x2, y1, zb), (x1, y2, zb)),     # bottom
                       ((x1, y1, zb), (x2, y1, zb), (x1, y1, z)),      # four thin sides
                       ((x1, y2, zb), (x2, y2, zb), (x1, y2, z)),
                       ((x1, y1, zb), (x1, y2, zb), (x1, y1, z)),
                       ((x2, y1, zb), (x2, y2, zb), (x2, y1, z))):
        s.add_meshed_quad(p0, p1, p2, max_dim=coarse_dim, edge_fraction=edge_fraction)
    return s


def solve(surfaces, eps_r=1.0, iter_tol=1e-4, expansion_order=2, partitioning_depth=None):
    """surfaces: list of Surface (names must be unique).  Returns (names, C) with C the Maxwell capacitance matrix
    in fF (diagonal > 0, off-diagonal < 0).  Homogeneous dielectric eps_r everywhere."""
    p = fc.Problem(title="sens")
    p.iter_tol = iter_tol
    p.expansion_order = expansion_order
    if partitioning_depth is not None:
        # FastCap2's automatic depth is fine for wires alone (checked against depth 0 = exact: 0.1%), but with a big
        # ground plate the multipole error on the plate's large charge swamps small couplings (A-B 25% high).
        # Depth 3 (more interactions done exactly) came within 3% of depth 2 at 10x less time.
        p.partitioning_depth = partitioning_depth
    for s in surfaces:
        p.add(s, outside_perm=eps_r)
    cm = np.array(p.solve())  # farads for lengths in metres
    names = [n.split('%')[0] for n in p.conductors()]  # FastCap appends %GROUPn to every conductor name
    return names, cm * 1e-6 * 1e15  # length unit um -> m scales C linearly; F -> fF


def coupling(names, C, a, b):
    """positive coupling capacitance between two named conductors (fF)"""
    return -C[names.index(a), names.index(b)]


def ground(names, C, a):
    """capacitance of conductor a to everything not in the matrix = row sum of the Maxwell matrix"""
    return C[names.index(a)].sum()


def solve_with_charges(surfaces, eps_r=1.0, iter_tol=1e-4, expansion_order=2, partitioning_depth=None):
    """Like solve(), plus FastCap2's own panel charges (needs FastCap2 built with Patch_Fastcap2.py).

    Returns (names, C, panels) with
        panels["corners"]  (N, 4, 3) panel corners in um (triangles repeat their last corner)
        panels["cond"]     (N,)      index into names of the conductor the panel belongs to
        panels["area"]     (N,)      um^2
        panels["q"]        (N, n)    charge in fC on each panel when conductor j is at 1 V and all others at 0 V
                                     (so panels["q"][panel_on_i, j].sum() == C[i, j])
    """
    import os, tempfile
    fd, path = tempfile.mkstemp(suffix=".fc2q"); os.close(fd); os.remove(path)
    old = os.environ.get("FASTCAP2_CHARGE_FILE")
    os.environ["FASTCAP2_CHARGE_FILE"] = path
    try:
        names, C = solve(surfaces, eps_r, iter_tol, expansion_order, partitioning_depth)
    finally:
        if old is None:
            del os.environ["FASTCAP2_CHARGE_FILE"]
        else:
            os.environ["FASTCAP2_CHARGE_FILE"] = old
    if not os.path.exists(path):
        raise RuntimeError("FastCap2 wrote no panel charges: it is the stock build. Run  python3 Patch_Fastcap2.py")
    d = np.loadtxt(path, ndmin=2); os.remove(path)
    n = len(names)
    cols = [d[d[:, 0] == j + 1] for j in range(n)]          # FastCap2 numbers conductors from 1
    first = cols[0]
    panels = {"corners": first[:, 3:15].reshape(-1, 4, 3), "cond": first[:, 1].astype(int) - 1,
              "area": first[:, 16], "q": np.stack([c[:, 15] for c in cols], axis=1)}
    # same unit chain as the matrix: calibrate on the matrix itself and check every entry
    scale = C[0, 0] / panels["q"][panels["cond"] == 0, 0].sum()
    panels["q"] *= scale
    # FastCap2 returns the matrix symmetrised ((Cij + Cji)/2, see symmetrize_and_clean); the panel charges are the raw,
    # unsymmetrised columns.  Rebuild the raw matrix, symmetrise it the same way, and it must equal C.
    raw = np.array([[panels["q"][panels["cond"] == i, j].sum() for j in range(n)] for i in range(n)])
    panels["raw_matrix"] = raw
    assert np.allclose(0.5 * (raw + raw.T), C, rtol=1e-6, atol=1e-9 * abs(C).max()), "panel charges do not add up to C"
    return names, C, panels