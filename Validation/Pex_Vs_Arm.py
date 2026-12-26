#!/usr/bin/env python3
"""Rebuild every arm-study case (Arm_Study.py) as a DEF, run pex with the arm factors on it, and compare with the
FastCap2 value of that case.  Checks pex's arm measurement, neighbour detection and the factor model end to end.
    cd /home/stavan/PEX_Tool/Cap_Table_Generator
    python3 Pex_Vs_Arm.py --pex /home/stavan/PEX_Tool/SAM_PEX/pex --tech /home/stavan/PEX_Tool/SAM_PEX/Tables/Tech_Capbench.cfg
Options: --only met1-met2/min-cut  (substring filter), --arm off (pex without the arm factors, for comparison)."""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, collections, json, os, re, statistics, subprocess, sys, tempfile, types
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import Arm_Study as S

ap = argparse.ArgumentParser()
ap.add_argument("--pex", required=True); ap.add_argument("--tech", required=True)
ap.add_argument("--jsonl", default=os.path.join(HERE, "..", "Crossings", "Arm_Study.jsonl"))
ap.add_argument("--only", default=None); ap.add_argument("--arm", default="on", choices=("on", "off"))
ap.add_argument("--verbose", action="store_true")
a = ap.parse_args()
st = types.SimpleNamespace(mesh=0.08, diel_mesh=0.3)
res = S.load(a.jsonl)
OFF, DBU = 20.0, 1000
i = lambda v: int(round((v + OFF) * DBU))


def wire(name, layer, lo3, hi3, along_x):
    """written along its own direction, even when shorter than its width (a wire cut down to the crossing square)"""
    x1, y1, x2, y2 = lo3[0], lo3[1], hi3[0], hi3[1]
    if along_x:
        yc = (y1 + y2) / 2
        return f"   - {name}\n      + ROUTED {layer} {int(round((y2 - y1) * DBU))} ( {i(x1)} {i(yc)} ) ( {i(x2)} * ) ;\n"
    xc = (x1 + x2) / 2
    return f"   - {name}\n      + ROUTED {layer} {int(round((x2 - x1) * DBU))} ( {i(xc)} {i(y1)} ) ( * {i(y2)} ) ;\n"


def layer_of(z):
    for n, L in S.LAYERS.items():
        if abs(L["z"] - z) < 1e-9:
            return n


rows = []
cases = [cid for cid in S.CASES if not a.only or a.only in cid]
for cid in cases:
    k = S.key(cid, st)
    if k not in res:
        continue
    c = S.CASES[cid]
    win, conds = S.build(c, 0.08)
    nets = [wire("A", c["lo"], *conds["A"][0][:2], True), wire("B", c["hi"], *conds["B"][0][:2], False)]
    for n, (lo3, hi3, _) in enumerate(conds.get("ENV", [])):
        lay = layer_of(lo3[2])
        nets.append(wire(f"n{n}", lay, lo3, hi3, lay == c["lo"]))
    d = ("VERSION 5.7 ;\nDESIGN T ;\nUNITS DISTANCE MICRONS 1000 ;\nDIEAREA ( 0 0 ) ( 40000 40000 ) ;\n\n"
         f"SPECIALNETS {len(nets)} ;\n" + "".join(nets) + "END SPECIALNETS\n\nEND DESIGN\n")
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "t.def"); open(p, "w").write(d)
        sx = os.path.join(tmp, "t.sampex")
        cmd = [a.pex, p, a.tech, sx, "--interlayer=on", f"--arm={a.arm}"]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode != 0 or not os.path.exists(sx):
            keep = os.path.join(HERE, "Pex_Vs_Arm_Failed.def")
            open(keep, "w").write(d)
            sys.exit(f"pex failed on case {cid} (exit code {out.returncode}).  DEF kept as {keep}\n"
                     f"command: {' '.join(cmd[:1] + [keep] + cmd[2:3] + ['out.sampex'] + cmd[4:])}\n"
                     f"--- pex stdout (last lines) ---\n{out.stdout[-2000:]}\n--- pex stderr ---\n{out.stderr[-2000:]}")
        s = json.load(open(sx))
    names = [n["name"] for n in s["nets"]]
    v = sum(cc["side_fF"] + cc["overlap_fF"] for cc in s["coupling"] if {names[cc["a"]], names[cc["b"]]} == {"A", "B"})
    fc = res[k]["AB"]
    rows.append((cid, fc, v))
    if a.verbose:
        print(f"   {cid:50s} FC {fc:.5f}  pex {v:.5f}  {100 * (v / fc - 1):+6.1f}%", flush=True)
groups = collections.defaultdict(list)
for cid, fc, v in rows:
    p, env = cid.split("/")[1:3]
    kind = cid.split("/")[3].split()[0]
    groups[(env, kind)].append(100 * (v / fc - 1))
print(f"{len(rows)} cases.  pex vs FastCap2 (%), arm factors {a.arm}:")
print(f"   {'setting':10s} {'cases':12s} {'n':>4s} {'median':>8s} {'max |err|':>10s}")
for (env, kind), e in sorted(groups.items()):
    print(f"   {env:10s} {kind:12s} {len(e):4d} {statistics.median(e):+8.1f} {max(abs(x) for x in e):10.1f}")
worst = sorted(rows, key=lambda r: -abs(r[2] / r[1] - 1))[:10]
print("worst:")
for cid, fc, v in worst:
    print(f"   {cid:50s} FC {fc:.5f}  pex {v:.5f}  {100 * (v / fc - 1):+6.1f}%")