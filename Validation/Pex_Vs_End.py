#!/usr/bin/env python3
"""Rebuild every end-study case (End_Study.py) as a DEF, run pex on it with and without the stretch-end term, and
compare with the FastCap2 value of that case.  Checks pex's end detection (which wire goes on, how far) and the
table lookup end to end.
    cd /home/stavan/PEX_Tool/Cap_Table_Generator
    python3 Pex_Vs_End.py --pex /home/stavan/PEX_Tool/SAM_PEX/pex --tech /home/stavan/PEX_Tool/SAM_PEX/Tables/Tech_Capbench.cfg
Options: --only met1  (substring filter), --verbose."""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, collections, json, os, statistics, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import End_Study as S

ap = argparse.ArgumentParser()
ap.add_argument("--pex", required=True); ap.add_argument("--tech", required=True)
ap.add_argument("--jsonl", default=os.path.join(HERE, "..", "Line_Ends", "End_Study.jsonl"))
ap.add_argument("--only", default=None); ap.add_argument("--verbose", action="store_true")
a = ap.parse_args()
args = argparse.Namespace(mesh=0.08, diel_mesh=0.3, margin=1.0, depth=None, tol=1e-3)
res = S.G.load(a.jsonl)
OFF, DBU = 20.0, 1000
i = lambda v: int(round((v + OFF) * DBU))


def wire(name, layer, lo3, hi3):   # along x
    yc = (lo3[1] + hi3[1]) / 2
    return f"   - {name}\n      + ROUTED {layer} {int(round((hi3[1] - lo3[1]) * DBU))} ( {i(lo3[0])} {i(yc)} ) ( {i(hi3[0])} * ) ;\n"


def run(d, ends):
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "t.def"); open(p, "w").write(d)
        sx = os.path.join(tmp, "t.sampex")
        cmd = [a.pex, p, a.tech, sx, f"--ends={ends}"]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode != 0 or not os.path.exists(sx):
            keep = os.path.join(HERE, "Pex_Vs_End_Failed.def"); open(keep, "w").write(d)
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
    d = ("VERSION 5.7 ;\nDESIGN T ;\nUNITS DISTANCE MICRONS 1000 ;\nDIEAREA ( 0 0 ) ( 40000 40000 ) ;\n\n"
         "SPECIALNETS 2 ;\n" + wire("A", c["layer"], *conds["A"][0][:2]) + wire("B", c["layer"], *conds["B"][0][:2])
         + "END SPECIALNETS\n\nEND DESIGN\n")
    fc = res[k]["AB"]
    on, off = run(d, "on"), run(d, "off")
    rows.append((cid, fc, on, off))
    if a.verbose:
        print(f"   {cid:44s} FC {fc:.5f}  pex {on:.5f} ({100 * (on / fc - 1):+6.1f}%)  ends off {off:.5f} ({100 * (off / fc - 1):+6.1f}%)", flush=True)
groups = collections.defaultdict(list)
for cid, fc, on, off in rows:
    kind = cid.split("/")[3]
    kind = "checks: " + kind.split("|")[0].replace("+1", "") if ("wide" in kind or "|B" in kind or kind.startswith("stop|A")) else \
        ("both stop" if kind == "stop|stop" else "one goes on")
    r = float(cid.split("/r")[-1])
    groups[(kind, "r<=0.3" if r <= 0.3 else "r>0.3")].append((100 * (on / fc - 1), 100 * (off / fc - 1)))
print(f"{len(rows)} cases.  pex vs FastCap2 (%), with the end term (ON) and without (OFF):")
print(f"   {'cases':28s} {'r':7s} {'n':>4s} {'ON median':>10s} {'ON max|err|':>12s} {'OFF median':>11s} {'OFF max|err|':>13s}")
for key_, e in sorted(groups.items()):
    on = [x[0] for x in e]; off = [x[1] for x in e]
    print(f"   {key_[0]:28s} {key_[1]:7s} {len(e):4d} {statistics.median(on):+10.1f} {max(abs(x) for x in on):12.1f}"
          f" {statistics.median(off):+11.1f} {max(abs(x) for x in off):13.1f}")
worst = sorted(rows, key=lambda r: -abs(r[2] / r[1] - 1))[:12]
print("worst (ON):")
for cid, fc, on, off in worst:
    print(f"   {cid:44s} FC {fc:.5f}  pex {on:.5f}  {100 * (on / fc - 1):+6.1f}%")