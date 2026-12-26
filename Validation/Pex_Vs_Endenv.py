#!/usr/bin/env python3
"""Rebuild every end-surroundings case (End_Env_Study.py) as a DEF, run pex on it with the stretch-end term ON and
OFF, and compare the A-B coupling with FastCap2.  Shows, per surrounding, how far the isolated end term is off.
    cd /home/stavan/PEX_Tool/Cap_Table_Generator
    python3 Pex_Vs_Endenv.py --pex /home/stavan/PEX_Tool/SAM_PEX/pex --tech /home/stavan/PEX_Tool/SAM_PEX/Tables/Tech_Capbench.cfg
Options: --only met1 (substring filter), --verbose, --env on|off (SAMELAYER_END_ENV for the "ON" runs, default on),
         --study combo (the End_Combo_Study.py cases instead).
Note: pex runs with CAP_ENV OFF (as on CapBench), so the metal planes do not change pex's per-um value either."""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, collections, json, os, statistics, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import End_Env_Study as S0

ap = argparse.ArgumentParser()
ap.add_argument("--pex", required=True); ap.add_argument("--tech", required=True)
ap.add_argument("--jsonl", default=os.path.join(HERE, "..", "Line_Ends", "End_Env_Study.jsonl"))
ap.add_argument("--only", default=None); ap.add_argument("--verbose", action="store_true")
ap.add_argument("--env", default="on", choices=("on", "off"))
ap.add_argument("--study", default="env", choices=("env", "combo"))
a = ap.parse_args()
if a.study == "combo":
    import End_Combo_Study as S
    if a.jsonl == os.path.join(HERE, "..", "Line_Ends", "End_Env_Study.jsonl"):
        a.jsonl = os.path.join(HERE, "..", "Line_Ends", "End_Combo_Study.jsonl")
else:
    S = S0
args = argparse.Namespace(mesh=0.08, diel_mesh=0.3, margin=1.0, depth=None, tol=1e-3)
res = S.G.load(a.jsonl)
OFF, DBU = 30.0, 1000
i = lambda v: int(round((v + OFF) * DBU))


def rect(layer, lo3, hi3):
    x1, y1, x2, y2 = lo3[0], lo3[1], hi3[0], hi3[1]
    if x2 - x1 >= y2 - y1:
        return f"      + ROUTED {layer} {int(round((y2 - y1) * DBU))} ( {i(x1)} {i((y1 + y2) / 2)} ) ( {i(x2)} * )\n"
    return f"      + ROUTED {layer} {int(round((x2 - x1) * DBU))} ( {i((x1 + x2) / 2)} {i(y1)} ) ( * {i(y2)} )\n"


def layer_at(z):
    for n, L in S.G.LAYERS.items():
        if abs(L["z"] - z) < 1e-9:
            return n


def run(d, ends):
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "t.def"); open(p, "w").write(d)
        sx = os.path.join(tmp, "t.sampex")
        cmd = [a.pex, p, a.tech, sx, f"--ends={ends}", f"--end-env={a.env}"]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode != 0 or not os.path.exists(sx):
            keep = os.path.join(HERE, "Pex_Vs_Endenv_Failed.def"); open(keep, "w").write(d)
            sys.exit(f"pex failed (exit code {out.returncode}); DEF kept as {keep}\n{out.stdout[-1500:]}\n{out.stderr[-1500:]}")
        s = json.load(open(sx))
    names = [n["name"] for n in s["nets"]]
    return sum(cc["side_fF"] + cc["overlap_fF"] for cc in s["coupling"] if {names[cc["a"]], names[cc["b"]]} == {"A", "B"})


cases = S.make_cases(S.LAYERS)
rows = []
for cid, c in cases.items():
    if a.only and a.only not in cid:
        continue
    k = S.key(cid, c, args)
    if k not in res:
        continue
    win, conds = S.build(c, 0.08)
    nets = []
    for name in ("A", "B", "C", "D", "ENV"):
        if name not in conds:
            continue
        parts = [rect(layer_at(lo3[2]), lo3, hi3) for lo3, hi3, _ in conds[name]]
        parts = [parts[0]] + [q.replace("      + ROUTED", "      NEW", 1) for q in parts[1:]]
        nets.append(f"   - {name}\n" + "".join(parts) + "      ;\n")
    d = ("VERSION 5.7 ;\nDESIGN T ;\nUNITS DISTANCE MICRONS 1000 ;\nDIEAREA ( 0 0 ) ( 60000 60000 ) ;\n\n"
         f"SPECIALNETS {len(nets)} ;\n" + "".join(nets) + "END SPECIALNETS\n\nEND DESIGN\n")
    fc = res[k]["AB"]
    on, off = run(d, "on"), run(d, "off")
    rows.append((cid, fc, on, off))
    if a.verbose:
        print(f"   {cid:56s} FC {fc:.5f}  ends on {on:.5f} ({100 * (on / fc - 1):+6.1f}%)  off {off:.5f} ({100 * (off / fc - 1):+6.1f}%)", flush=True)
groups = collections.defaultdict(list)
for cid, fc, on, off in rows:
    _, lay, s, env, nm, r = cid.split("/")
    kind = "stagger" if env == "stagger" else f"{env}, {'both stop' if nm.startswith('stop') else 'A goes on'}"
    groups[kind].append((100 * (on / fc - 1), 100 * (off / fc - 1)))
print(f"{len(rows)} cases.  pex vs FastCap2 (%), stretch ends ON (surroundings {a.env}) and OFF:")
print(f"   {'surroundings':32s} {'n':>4s} {'ON median':>10s} {'ON max|err|':>12s} {'OFF median':>11s} {'OFF max|err|':>13s}")
for kk, e in sorted(groups.items()):
    on = [x[0] for x in e]; off = [x[1] for x in e]
    print(f"   {kk:32s} {len(e):4d} {statistics.median(on):+10.1f} {max(abs(x) for x in on):12.1f}"
          f" {statistics.median(off):+11.1f} {max(abs(x) for x in off):13.1f}")
worst = sorted(rows, key=lambda r: -abs(r[2] / r[1] - 1))[:12]
print("worst (ON):")
for cid, fc, on, off in worst:
    print(f"   {cid:56s} FC {fc:.5f}  pex {on:.5f}  {100 * (on / fc - 1):+6.1f}%")