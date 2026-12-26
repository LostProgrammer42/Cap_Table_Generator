#!/usr/bin/env python3
"""Build and install FastCap2 (pip package, MIT) with a small patch that writes the solved PANEL CHARGES to a file.

Why: the stock Python binding only returns the capacitance matrix.  The patch adds ~20 lines to src/capsolve.cc: after
each column solve (one conductor at 1 V, the rest at 0 V) it appends one line per conductor panel to the file named by
the environment variable FASTCAP2_CHARGE_FILE:

    driven_cond  panel_cond  shape  x0 y0 z0  x1 y1 z1  x2 y2 z2  x3 y3 z3  charge  area

(corners in global coordinates, charge = outer_perm * q exactly as FastCap2 sums it into the matrix).  With the
variable unset FastCap2 behaves exactly as before.  The solver itself is not touched.

    python3 Patch_Fastcap2.py            # downloads the sdist, patches, pip-installs (needs a C++ compiler)
    python3 Patch_Fastcap2.py --check    # only tests whether the installed FastCap2 is the patched one
"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import os, subprocess, sys, tarfile, tempfile, glob

ANCHOR = '    if (sys->dmpchg == DMPCHG_LAST) {\n      sys->msg("\\nPanel charges, iteration %d\\n", iter);'
PATCH = r'''    /* SAM_Pex patch: write every conductor panel (corners + real charge) for this driven column to the file
       named by FASTCAP2_CHARGE_FILE (appended; the caller deletes it before solve). */
    if (const char *chgfile = getenv("FASTCAP2_CHARGE_FILE")) {
      if (FILE *fp = fopen(chgfile, "a")) {
        for (charge *pc = chglist; pc != NULL; pc = pc->next) {
          if (pc->dummy || pc->surf->type != CONDTR) continue;
          /* corners are stored in the panel's local frame: global = centroid + c0*X + c1*Y + c2*Z */
          fprintf(fp, "%d %d %d", cond, pc->cond, pc->shape);
          for (int c = 0; c < 4; c++) {
            int cc = c < pc->shape ? c : pc->shape - 1;
            for (int k = 0; k < 3; k++) {
              double g = (k == 0 ? pc->x : k == 1 ? pc->y : pc->z)
                       + pc->corner[cc][0] * pc->X[k] + pc->corner[cc][1] * pc->Y[k] + pc->corner[cc][2] * pc->Z[k];
              fprintf(fp, " %.9g", g);
            }
          }
          fprintf(fp, " %.9g %.9g\n", pc->surf->outer_perm * q[pc->index], pc->area);
        }
        fclose(fp);
      }
    }

'''


def check():
    import numpy as np
    import fastcap2 as fc
    f = tempfile.mktemp(suffix=".txt")
    os.environ["FASTCAP2_CHARGE_FILE"] = f
    s = fc.Surface(); s.name = "a"
    s.add_meshed_quad((0, 0, 0), (1, 0, 0), (0, 1, 0), num=2)
    p = fc.Problem(); p.add(s); C = p.solve()
    del os.environ["FASTCAP2_CHARGE_FILE"]
    if not os.path.exists(f):
        print("FastCap2 is installed but NOT patched (no charge file written)"); return False
    d = np.loadtxt(f, ndmin=2); os.remove(f)
    ratio = C[0][0] / d[:, -2].sum()
    print(f"patched FastCap2 OK: {len(d)} panels written, matrix/charge-sum = {ratio:.6g} (should be 4*pi*eps0 = 1.11265e-10)")
    return abs(ratio / 1.11265005605e-10 - 1) < 1e-4


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(0 if check() else 1)
    work = tempfile.mkdtemp(prefix="fastcap2_build_")
    subprocess.check_call([sys.executable, "-m", "pip", "download", "--no-binary", ":all:", "--no-deps",
                           "FastCap2==2.1", "-d", work])
    tarfile.open(glob.glob(os.path.join(work, "*.tar.gz"))[0]).extractall(work)
    src = glob.glob(os.path.join(work, "*", "src", "capsolve.cc"))[0]
    text = open(src).read()
    if "SAM_Pex patch" not in text:
        if text.count(ANCHOR) != 1:
            sys.exit("could not find the patch location in capsolve.cc (different FastCap2 version?)")
        text = "#include <cstdlib>\n#include <cstdio>\n" + text.replace(ANCHOR, PATCH + ANCHOR)
        open(src, "w").write(text)
    pkg = os.path.dirname(os.path.dirname(src))
    extra = ["--break-system-packages"] if "--break-system-packages" in sys.argv else []
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", *extra, pkg])
    print("built in", pkg)
    # run the check in a fresh interpreter so the new module is loaded
    sys.exit(subprocess.call([sys.executable, __file__, "--check"]))