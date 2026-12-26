#!/usr/bin/env bash
# Install everything the calibration needs: FastCap2 (the field solver), numpy / scipy, and the pex binary.
# Works on Ubuntu / Debian (a laptop or a fresh AWS machine).  Run from anywhere:
#
#   bash Install_Fastcap2.sh                    # system packages, a Python environment, FastCap2, pex
#   bash Install_Fastcap2.sh --patched          # FastCap2 with our panel-charge patch (Patch_Fastcap2.py)
#   bash Install_Fastcap2.sh --venv ~/sampex_env    # where the Python environment goes (default ~/sampex_env)
#   bash Install_Fastcap2.sh --no-venv          # install into the Python that is active now (conda, venv, ...)
#   bash Install_Fastcap2.sh --no-apt           # skip the system packages (no sudo, or already installed)
#
# The patch only adds an option to write FastCap2's panel charges to a file (environment variable
# FASTCAP2_CHARGE_FILE); the solver itself is not changed.  The tables do NOT need it: only
# Fc_Helpers.solve_with_charges uses it.  Without the variable a patched FastCap2 gives exactly the same results.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"          # Cap_Table_Generator/Solver_Setup
CTG="$(dirname "$HERE")"                                       # Cap_Table_Generator
PEX_DIR="$(dirname "$CTG")/SAM_PEX"                            # SAM_PEX, next to Cap_Table_Generator
VENV="$HOME/sampex_env"; USE_VENV=1; APT=1; PATCHED=0

while [ $# -gt 0 ]; do
  case "$1" in
    --venv) VENV="$2"; shift 2 ;;
    --no-venv) USE_VENV=0; shift ;;
    --no-apt) APT=0; shift ;;
    --patched) PATCHED=1; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)"; exit 1 ;;
  esac
done

say() { printf '\n== %s\n' "$*"; }

if [ "$APT" = 1 ]; then
  say "system packages (C++ compiler, Python headers, venv, git)"
  SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
  $SUDO apt-get update -y
  $SUDO apt-get install -y build-essential python3 python3-dev python3-venv python3-pip git tmux
fi

if [ "$USE_VENV" = 1 ]; then
  say "Python environment: $VENV"
  [ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
  PY="$VENV/bin/python"
else
  PY="$(command -v python3)"
  say "using the active Python: $PY"
fi
"$PY" -m pip install --upgrade pip wheel setuptools

say "numpy, scipy"
"$PY" -m pip install numpy scipy

if [ "$PATCHED" = 1 ]; then
  say "FastCap2 2.1 with the panel-charge patch (builds from source, a few minutes)"
  "$PY" "$HERE/Patch_Fastcap2.py"
else
  say "FastCap2 2.1 (builds from source if there is no ready-made wheel, a few minutes)"
  "$PY" -m pip install "FastCap2==2.1"
fi

say "test: two 1 um cubes 1 um apart in vacuum"
"$PY" - <<'EOF'
import fastcap2 as fc, numpy as np
def cube(name, x):
    s = fc.Surface(); s.name = name
    for p0, p1, p2 in (((x, 0, 0), (x + 1, 0, 0), (x, 1, 0)), ((x, 0, 1), (x + 1, 0, 1), (x, 1, 1)),
                       ((x, 0, 0), (x + 1, 0, 0), (x, 0, 1)), ((x, 1, 0), (x + 1, 1, 0), (x, 1, 1)),
                       ((x, 0, 0), (x, 1, 0), (x, 0, 1)), ((x + 1, 0, 0), (x + 1, 1, 0), (x + 1, 0, 1))):
        s.add_meshed_quad(p0, p1, p2, num=4)
    return s
p = fc.Problem(); p.add(cube("A", 0)); p.add(cube("B", 2))
C = np.array(p.solve()) * 1e-6 * 1e15          # um geometry -> fF
print(f"FastCap2 works: C_AB = {-C[0, 1]:.4f} fF, C_AA = {C[0, 0]:.4f} fF  (expect about 0.027 and 0.082)")
EOF

if [ "$PATCHED" = 1 ]; then "$PY" "$HERE/Patch_Fastcap2.py" --check; fi

if [ -f "$PEX_DIR/Pex_Test.cpp" ]; then
  say "pex: $PEX_DIR/pex"
  (cd "$PEX_DIR" && g++ -O2 -std=c++17 -o pex Pex_Test.cpp)
  echo "built $PEX_DIR/pex"
else
  echo; echo "(no SAM_PEX folder next to Cap_Table_Generator: pex not built; Calibrate.py --check needs it)"
fi

say "done"
if [ "$USE_VENV" = 1 ]; then
  echo "Before each session:   source $VENV/bin/activate"
fi
echo "Then, in $CTG:   python3 Calibrate.py --stack Stacks/Stack_Capbench.cfg --list"