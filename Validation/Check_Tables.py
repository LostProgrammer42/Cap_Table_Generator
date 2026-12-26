#!/usr/bin/env python3
"""Regenerate every pex table from the study results (.jsonl, no solving) and compare with SAM_PEX/Tables.

    python3 Validation/Check_Tables.py                    # the active stack (default Stacks/Stack_Capbench.cfg)
    python3 Validation/Check_Tables.py --tables DIR       # compare with another table folder
    python3 Validation/Check_Tables.py --compare A B      # two table folders (e.g. a fresh calibration vs the
                                                          # current tables): largest relative difference per table

Comment lines (#) and blank lines are ignored: only the numbers have to match.  Exit code 0 = all identical.
"""
import argparse, os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES = [  # (script, table file in SAM_PEX/Tables)
    ("Same_Layer/Captable_Far.py", "Captable_Capbench.cfg"),
    ("Crossings/Interlayer_Gen.py", "Interlayer_Capbench.cfg"),
    ("Crossings/Arm_Study.py", "Interlayer_Arm_Capbench.cfg"),
    ("Line_Ends/End_Combo_Study.py", "Endtable_Capbench.cfg"),
    ("Ground/Ground_V3_Fit.py", "Ground_V3_Capbench.cfg"),
]


def numbers(path):
    out = []
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line.split())
    return out


def same_line(p, q):
    """two table lines equal, numbers allowed to differ by rounding noise: a least-squares fit on another machine
    (other numpy / BLAS) can give 4e-16 instead of 2e-16 for a coefficient whose feature is always 0"""
    if len(p) != len(q):
        return False
    for a, b in zip(p, q):
        if a == b:
            continue
        try:
            fa, fb = float(a), float(b)
        except ValueError:
            return False
        if abs(fa - fb) > 1e-12:                     # every other number is printed the same to the last digit
            return False
    return True


def compare(dir_a, dir_b):
    """every table in both folders: same layout, and the largest relative difference of its numbers"""
    names = sorted(n for n in os.listdir(dir_a) if n.endswith(".cfg") and os.path.exists(os.path.join(dir_b, n)))
    if not names:
        sys.exit(f"no table of the same name in {dir_a} and {dir_b}")
    bad = 0
    for n in names:
        x, y = numbers(os.path.join(dir_a, n)), numbers(os.path.join(dir_b, n))
        worst, where, layout = 0.0, "", len(x) == len(y)
        for i, (p, q) in enumerate(zip(x, y)):
            if len(p) != len(q):
                layout = False; break
            for u, v in zip(p, q):
                if u == v:
                    continue
                try:
                    fu, fv = float(u), float(v)
                except ValueError:
                    if n.startswith("Tech_"):          # a tech file names its tables: Captable_A.cfg vs Captable_B.cfg
                        continue
                    layout = False; break
                d = abs(fu - fv) / max(abs(fu), abs(fv), 1e-3)   # relative; numbers below 1e-3 count as absolute
                if d > worst:
                    worst, where = d, f"data line {i + 1}: {' '.join(p)}  |  {' '.join(q)}"
            if not layout:
                break
        if not layout:
            print(f"DIFF  {n}: the tables do not have the same rows / columns"); bad += 1
        else:
            print(f"{'same' if worst == 0 else 'close' if worst < 1e-3 else 'DIFF':<5} {n}: largest relative difference "
                  f"{100 * worst:.4f}%" + (f"\n        at {where[:160]}" if worst >= 1e-3 else ""))
            bad += worst >= 1e-3
    print("all tables within 0.1%" if not bad else f"{bad} table(s) differ by more than 0.1%")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", default=os.path.join(os.path.dirname(ROOT), "SAM_PEX", "Tables"))
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    a = ap.parse_args()
    if a.compare:
        sys.exit(1 if compare(*a.compare) else 0)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for script, name in TABLES:
            new = os.path.join(tmp, name)
            r = subprocess.run([sys.executable, os.path.join(ROOT, script), "--write", new], capture_output=True, text=True)
            ref = os.path.join(a.tables, name)
            if r.returncode != 0 or not os.path.exists(new):
                print(f"FAIL  {name}: {script} --write failed\n{r.stderr[-800:]}"); bad += 1; continue
            if not os.path.exists(ref):
                print(f"FAIL  {name}: not in {a.tables}"); bad += 1; continue
            x, y = numbers(new), numbers(ref)
            if x != y and len(x) == len(y) and all(same_line(p, q) for p, q in zip(x, y)):
                print(f"same  {name}  ({len(x)} lines of numbers; some differ only by rounding noise, below 1e-12)")
            elif x == y:
                print(f"same  {name}  ({len(x)} lines of numbers)")
            else:
                diff = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
                print(f"DIFF  {name}: first difference at data line {diff + 1}"
                      f"  new {' '.join(x[diff]) if diff < len(x) else '(end)'}  |  old {' '.join(y[diff]) if diff < len(y) else '(end)'}")
                bad += 1
    print("all tables identical" if not bad else f"{bad} table(s) differ")
    sys.exit(1 if bad else 0)