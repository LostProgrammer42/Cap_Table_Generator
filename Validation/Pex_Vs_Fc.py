"""Rebuild every inter-layer generator case as a DEF, run pex with the inter-layer table on it, and compare with
the FastCap2 value of that case.  Table points must come back exactly; the check cases show the model's error.
Run from /home/stavan/PEX_Tool/Cap_Table_Generator/Validation:
   python3 Pex_Vs_Fc.py --gen ../Crossings --jsonl ../Crossings/Interlayer_Gen.jsonl --pex <pex folder>/pex --tech <pex folder>/Tables/Tech_Capbench.cfg
Writes Pex_Vs_Fc.json; prints one line per case.  --only X/met1-met2/  limits it to some cases."""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import argparse, json, os, re, subprocess, sys, tempfile, types, importlib.util
ap = argparse.ArgumentParser()
ap.add_argument("--gen", required=True); ap.add_argument("--jsonl", required=True)
ap.add_argument("--pex", required=True); ap.add_argument("--tech", required=True)
ap.add_argument("--only", default=None, help="substring filter on case names")
a = ap.parse_args()
sys.path.insert(0, a.gen); sys.argv = sys.argv[:1]
spec = importlib.util.spec_from_file_location("g", os.path.join(a.gen, "Interlayer_Gen.py"))
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
gs = types.SimpleNamespace(mesh=0.08, diel_mesh=0.3)
res = g.load(a.jsonl)
OFF = 20.0
def dbu(x): return int(round((x + OFF) * 1000))
def wire(name, layer, w, x1, y1, x2, y2):
    if y1 == y2: return f"   - {name}\n      + ROUTED {layer} {dbu(w)-int(OFF*1000)} ( {dbu(x1)} {dbu(y1)} ) ( {dbu(x2)} * ) ;\n"
    return f"   - {name}\n      + ROUTED {layer} {dbu(w)-int(OFF*1000)} ( {dbu(x1)} {dbu(y1)} ) ( * {dbu(y2)} ) ;\n"
def build(c):
    lo, hi, wA, wB = c["lo"], c["hi"], c["wA"], c["wB"]
    nets = []
    if c["kind"] == "cross":
        L = g.X_L
        nets.append(wire("A", lo, wA, -L/2, 0, L/2, 0)); nets.append(wire("B", hi, wB, 0, -L/2, 0, L/2))
        for k, (cy, w) in enumerate(c["nbs"]["A"]): nets.append(wire(f"na{k}", lo, w, -L/2, cy, L/2, cy))
        for k, (cx, w) in enumerate(c["nbs"]["B"]): nets.append(wire(f"nb{k}", hi, w, cx, -L/2, cx, L/2))
        length = None
    else:
        L = 3.0; d = c["d"]
        nets.append(wire("A", lo, wA, 0, 0, L, 0)); nets.append(wire("B", hi, wB, 0, d, L, d))
        for k, (cy, w) in enumerate(c["nbs"]["A"]): nets.append(wire(f"na{k}", lo, w, 0, cy, L, cy))
        for k, (cy, w) in enumerate(c["nbs"]["B"]): nets.append(wire(f"nb{k}", hi, w, 0, d + cy, L, d + cy))
        length = L
    s = ("VERSION 5.7 ;\nDESIGN T ;\nUNITS DISTANCE MICRONS 1000 ;\nDIEAREA ( 0 0 ) ( 40000 40000 ) ;\n\n"
         f"SPECIALNETS {len(nets)} ;\n" + "".join(nets) + "END SPECIALNETS\n\nEND DESIGN\n")
    return s, length
rows = []
tmp = tempfile.mkdtemp()
for cid, c in g.CASES.items():
    if a.only and a.only not in cid: continue
    true = g.value(cid, res, gs)
    if true is None: continue
    s, length = build(c)
    p = os.path.join(tmp, "t.def"); open(p, "w").write(s)
    out = subprocess.run([a.pex, p, a.tech, os.path.join(tmp, "t.sampex")], capture_output=True, text=True).stdout
    m = re.search(r"^\s+A\s+B\s+(\S+)\s+(\S+)\s+(\S+)", out, re.M) or re.search(r"^\s+B\s+A\s+(\S+)\s+(\S+)\s+(\S+)", out, re.M)
    val = float(m.group(2)) if m else 0.0
    if length: val /= length
    rows.append((cid, true, val))
    print(f"{cid:45s} true {true:.5f}  pex {val:.5f}  {100*(val/true-1):+6.1f}%", flush=True)
json.dump(rows, open("Pex_Vs_Fc.json", "w"))
import collections
grp = collections.defaultdict(list)
for cid, t, v in rows:
    p = cid.split("/")
    part = p[2] + (" " + p[3] if p[0] == "P" and p[2] in ("psi", "k") else "")
    grp[(p[0], part)].append((cid, v / t - 1))
print("\nby group (X = crossing, P = parallel):")
for k in sorted(grp):
    e = [abs(x[1]) for x in grp[k]]; w = max(grp[k], key=lambda x: abs(x[1]))
    print(f"  {k[0]} {k[1]:12s} n={len(e):3d}  mean|err| {100 * sum(e) / len(e):5.1f}%  worst {100 * w[1]:+6.1f}%  ({w[0]})")