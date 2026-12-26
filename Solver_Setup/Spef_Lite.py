"""minimal reader for CapBench capacitance-only SPEF: returns {net: total_pF}, {(a,b): coupling_pF}"""
import os as _os, sys as _sys  # Cleanup Dec 23: the study folders and SAM_PEX/Tools on the import path
_R = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_R, _d) for _d in ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")] + [_os.path.join(_os.path.dirname(_R), "SAM_PEX", "Tools")]
import re
def norm(n):  # OpenRCX escapes: cs_registers_i\.mhpmcounter\[1903\]  -> RWCap: cs_registers_i.mhpmcounter1903
    return n.replace("\\", "").replace("[", "").replace("]", "")
def read(path):
    names, tot, cpl = {}, {}, {}
    sec, cur = None, None
    for line in open(path):
        t = line.split()
        if not t: continue
        if t[0] == "*NAME_MAP": sec = "map"; continue
        if sec == "map" and t[0].startswith("*") and t[0][1:].isdigit():
            names[t[0]] = norm(" ".join(t[1:])); continue
        if t[0] == "*D_NET":
            sec = "net"; cur = names.get(t[1], norm(t[1])); tot[cur] = float(t[2]); continue
        if t[0] == "*CAP": sec = "cap"; continue
        if t[0] in ("*RES", "*END"): sec = None; continue
        if sec == "cap" and len(t) == 4:
            a, b = names.get(t[1], norm(t[1])), names.get(t[2], norm(t[2]))
            cpl[tuple(sorted((a, b)))] = float(t[3])
    return tot, cpl