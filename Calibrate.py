#!/usr/bin/env python3
"""SAMPEX calibration: one stack file in, every pex table and a tech file out (like OpenRCX's rules generation).

    python3 Calibrate.py --stack Stacks/Stack_X.cfg --list            # what is left to solve, and a rough time
    python3 Calibrate.py --stack Stacks/Stack_X.cfg --jobs 4          # everything: solve, write, check, cost
    python3 Calibrate.py --stack Stacks/Stack_X.cfg --solve --jobs 4  # only solve (resumable: stop and rerun any time)
    python3 Calibrate.py --stack Stacks/Stack_X.cfg --jobs 30 --ground-jobs 8   # a big machine: fewer ground solves at once
    python3 Calibrate.py --stack Stacks/Stack_X.cfg --write           # only the tables + tech file
    python3 Calibrate.py --stack Stacks/Stack_X.cfg --check           # only the self-check (pex vs FastCap2)
    python3 Calibrate.py --stack Stacks/Stack_X.cfg --cost            # only the cost report

Steps, in order (each one a study script, run with the stack and the results folder set for it):
    same-layer captable (Captable_Gen, Captable_Far) -> crossings and parallel runs (Interlayer_Gen) -> crossing arms
    (Arm_Study) -> line ends (End_Study, End_Env_Study, End_Combo_Study) -> ground (Ground_Density_Study,
    Ground_Gap_Study, then the Ground_V3_Fit fit)
  write   Captable_<N>.cfg, Interlayer_<N>.cfg, Interlayer_Arm_<N>.cfg, Endtable_<N>.cfg, Ground_V3_<N>.cfg and
          Tech_<N>.cfg in --out (default ../SAM_PEX/Tables/<N>), N = the stack file's name without "Stack_"
  check   cases that are NOT table points (widths and spacings between the grid points), solved in FastCap2 and
          extracted by pex with the new tech file: same-layer pairs and crossings.  Shows the table interpolation's
          error end to end.  Needs the pex binary (--pex, default ../SAM_PEX/pex).
  cost    solves and solver CPU time spent on this stack (to compare with training a model)

Results: Results/<N>/ (one folder per stack; never shared between stacks).  --results studies keeps them in the
studies' own folders, where the CapBench results already are (only allowed for a stack identical to CapBench's).
Cases that cannot be solved (e.g. out of memory) go in Stacks/Stack_<N>_Skip.txt, one name per line.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile, time, types

ROOT = os.path.dirname(os.path.abspath(__file__))
STUDY_DIRS = ("Solver_Setup", "Same_Layer", "Crossings", "Line_Ends", "Ground", "Validation")

# (step name, script, results file it writes) in the order they have to run
STEPS = [
    ("same-layer captable", "Same_Layer/Captable_Gen.py", "Captable_Gen.jsonl"),
    ("same-layer far rows", "Same_Layer/Captable_Far.py", "Captable_Far.jsonl"),
    ("same-layer outer sides", "Same_Layer/Outer_Study.py", "Outer_Study.jsonl"),
    ("crossings / parallel", "Crossings/Interlayer_Gen.py", "Interlayer_Gen.jsonl"),
    ("crossing corners", "Crossings/Cross_AB_Study.py", "Cross_AB_Study.jsonl"),
    ("crossing arms", "Crossings/Arm_Study.py", "Arm_Study.jsonl"),
    ("line ends", "Line_Ends/End_Study.py", "End_Study.jsonl"),
    ("line-end surroundings", "Line_Ends/End_Env_Study.py", "End_Env_Study.jsonl"),
    ("line-end combinations", "Line_Ends/End_Combo_Study.py", "End_Combo_Study.jsonl"),
    ("ground density", "Ground/Ground_Density_Study.py", "Ground_Density_Study.jsonl"),
    ("ground gaps", "Ground/Ground_Gap_Study.py", "Ground_Gap_Study.jsonl"),
]
# (table, script that writes it with --write)
TABLES = [
    ("Captable_{N}.cfg", "Same_Layer/Captable_Far.py"),
    ("Interlayer_{N}.cfg", "Crossings/Interlayer_Gen.py"),
    ("Interlayer_{N}.cfg", "Crossings/Cross_AB_Study.py"),       # adds the CORNER lines to the same file
    ("Interlayer_Arm_{N}.cfg", "Crossings/Arm_Study.py"),
    ("Endtable_{N}.cfg", "Line_Ends/End_Combo_Study.py"),
    ("Outer_{N}.cfg", "Same_Layer/Outer_Study.py"),
    ("Ground_V3_{N}.cfg", "Ground/Ground_V3_Fit.py"),
]
# Extra studies (V2), not part of the steps above: run them by hand.  Their tables and tech-file lines are written only when
# all their results are there.  (table, script, results files it needs, tech-file lines)
EXTRAS = [
    ("Third_Layer_{N}.cfg", "Crossings/Third_Layer_Env_Study.py", ("Third_Layer_Env_Study.jsonl", "Third_Layer_Study.jsonl"),
     ["# Crossings reduced for metal on the layer below / above them (Third_Layer_Env_Study); off: INTERLAYER_THIRD OFF.",
      "INTERLAYER_THIRD_FILE Third_Layer_{N}.cfg", "INTERLAYER_THIRD ON"]),
    ("Long_Arm_{N}.cfg", "Crossings/Long_Arm_Study.py", ("Long_Arm_Study.jsonl",),
     ["# Crossings of wires longer than the crossing table's 8 um (Long_Arm_Study); off: INTERLAYER_LONGARM OFF.",
      "INTERLAYER_LONGARM_FILE Long_Arm_{N}.cfg", "INTERLAYER_LONGARM ON"]),
]
BIG_BOX = "Ground_Iso_Big.jsonl"     # Ground/Ground_Iso_Big.py: the ground fit then uses it (--big-box) and GROUND_SECTION is 3


def say(msg=""):
    print(msg, flush=True)


# ------------------------------------------------------------------ setup
def setup(a):
    """set the stack and results folder for this process and every study it starts; returns (stack, N, env)"""
    a.stack = os.path.abspath(a.stack)
    os.environ["SAMPEX_STACK"] = a.stack
    N = os.path.splitext(os.path.basename(a.stack))[0]
    N = N[len("Stack_"):] if N.startswith("Stack_") else N
    if a.results == "studies":
        os.environ.pop("SAMPEX_RESULTS", None)
    else:
        a.results = os.path.abspath(a.results or os.path.join(ROOT, "Results", N))
        os.makedirs(a.results, exist_ok=True)
        os.environ["SAMPEX_RESULTS"] = a.results
    sys.path[:0] = [os.path.join(ROOT, d) for d in STUDY_DIRS]
    import Stack
    st = Stack.ACTIVE
    if a.results == "studies":
        ref = Stack.Stack(os.path.join(ROOT, "Stacks", "Stack_Capbench.cfg"))
        if (st.MEDIA, st.SUB_Z, st.LAYERS) != (ref.MEDIA, ref.SUB_Z, ref.LAYERS):
            sys.exit("--results studies is only for the CapBench stack (its results are in the study folders);"
                     " another stack gets its own folder: leave --results out")
    a.out = os.path.abspath(a.out or os.path.join(os.path.dirname(ROOT), "SAM_PEX", "Tables", N))
    env = dict(os.environ)
    return st, N, env


def results_file(a, step_script, name):
    return os.path.join(ROOT, os.path.dirname(step_script), name) if a.results == "studies" else os.path.join(a.results, name)


def pending(script, env):
    r = subprocess.run([sys.executable, os.path.join(ROOT, script)], env={**env, "SAMPEX_PENDING": "1"},
                       capture_output=True, text=True)
    for line in r.stdout.splitlines()[::-1]:
        if line.startswith("PENDING "):
            return int(line.split()[1])
    sys.exit(f"{script}: could not count its solves\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")


def mean_seconds(path):
    """mean solver seconds per result line (None if there are none)"""
    if not os.path.exists(path):
        return None
    t = [json.loads(l).get("sec", 0) for l in open(path) if l.strip()]
    return sum(t) / len(t) if t else None


# ------------------------------------------------------------------ list / solve
def do_list(a, st, N, env):
    say(st.describe()); say()
    say(f"results: {'the study folders' if a.results == 'studies' else a.results}")
    say(f"{'step':<24} {'solves left':>11} {'est. CPU h':>11}")
    total_n, total_h, unknown = 0, 0.0, False
    for name, script, rf in STEPS:
        n = pending(script, env)
        # time per solve: this stack's own results so far, else CapBench's (a rough guide: thicker or wider layers
        # mean more panels and slower solves)
        sec = mean_seconds(results_file(a, script, rf)) or mean_seconds(os.path.join(ROOT, os.path.dirname(script), rf))
        h = n * sec / 3600 if sec else None
        unknown |= h is None and n > 0
        total_n += n; total_h += h or 0
        say(f"{name:<24} {n:>11} {('-' if h is None else f'{h:.1f}'):>11}")
    jobs = max(1, a.jobs)
    say(f"{'total':<24} {total_n:>11} {total_h:>11.1f}" + ("  (some steps without a time estimate)" if unknown else ""))
    if total_n:
        say(f"about {total_h / jobs:.1f} h with --jobs {jobs} (solve times from CapBench; the real time depends on the stack)")
    return total_n


def do_solve(a, st, N, env):
    logs = os.path.join(a.results if a.results != "studies" else os.path.join(ROOT, "Results", N), "Logs")
    os.makedirs(logs, exist_ok=True)
    for name, script, rf in STEPS:
        n = pending(script, env)
        if n == 0:
            say(f"== {name}: nothing to solve"); continue
        jobs = a.ground_jobs if (a.ground_jobs and script.startswith("Ground/")) else a.jobs
        say(f"== {name}: {n} solves, {jobs} at a time  (log: {os.path.join(logs, os.path.basename(script)[:-3] + '.log')})")
        t0 = time.time()
        with open(os.path.join(logs, os.path.basename(script)[:-3] + ".log"), "a") as log:
            p = subprocess.Popen([sys.executable, os.path.join(ROOT, script), "--jobs", str(jobs)], env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                log.write(line)
                if a.verbose or line.lstrip().startswith("[") is False:
                    sys.stdout.write("   " + line)
                elif line.lstrip().startswith("["):           # progress lines: every 10th
                    k = line.lstrip()[1:].split("/")[0]
                    if k.isdigit() and int(k) % 10 == 0:
                        sys.stdout.write("   " + line)
                log.flush()                                   # so that tail -f / tee show progress as it happens
                sys.stdout.flush()
            p.wait()
        left = pending(script, env)
        say(f"   done in {(time.time() - t0) / 60:.1f} min, {left} left")
        if p.returncode != 0 or left:
            sys.exit(f"step '{name}' did not finish ({left} solves left, exit code {p.returncode}).  Rerun to retry; "
                     f"a case that can never be solved goes in {os.path.splitext(st.path)[0]}_Skip.txt")


# ------------------------------------------------------------------ write
def tech_file(st, N, a, extra_lines=()):
    L = [f"# Technology config for the {st.NAME} stack -- all lengths in um.",
         f"# Written by Cap_Table_Generator/Calibrate.py from {os.path.basename(st.path)} (heights, thicknesses, rules there).",
         "# z_bottom is measured from the same origin as the stack file's z (its substrate plate is at "
         f"z {st.SUB_Z[0]:g}..{st.SUB_Z[1]:g}).",
         "# LAYER  name   z_bottom  thickness  min_spacing  default_width"]
    L += [f"LAYER {n:<7} {v['z']:<9g} {v['t']:<10g} {v['s']:<12g} {v['w']:g}" for n, v in st.LAYERS.items()]
    L += [f"# The real dielectric is {len(st.MEDIA)} flat layers (stack file). pex uses one value:",
          "# it only enters the analytic model and the overlap term; the tables carry the rest.",
          f"EPS_R {st.PEX_EPS_R:g}", "FRINGE_FACTOR 1.0",
          "# How far sideways pex looks for same-layer neighbours (um); the captable has rows up to this distance.",
          f"HALO {st.HALO:g}"] + [f"HALO {n} {h:g}" for n, h in st.HALO_LAYER.items()] + ["",
          "COUPLING_MODEL TABLE", f"CAPTABLE_FILE Captable_{N}.cfg", "CAP_ENV OFF",
          "# Extra coupling at the ends of same-layer facing stretches (End_Study / End_Combo_Study); needs CAP_ENV OFF.",
          f"SAMELAYER_END_FILE Endtable_{N}.cfg", "SAMELAYER_END ON",
          "# v2: each end scaled by its surroundings (tables ENDINLINE / ENDFAR in the same file).",
          "SAMELAYER_END_ENV ON",
          "# ... also by metal of the longer wire's own net in front of the shorter wire's tip (comb cells).",
          "SAMELAYER_END_FACING ON",
          "# Same-layer pairs scaled for metal on the wires' outer sides, as in a bus (Outer_Study); off: SAMELAYER_OUTER OFF.",
          f"SAMELAYER_OUTER_FILE Outer_{N}.cfg", "SAMELAYER_OUTER ON",
          "# Adjacent-layer coupling from the FastCap2 inter-layer table (Interlayer_Gen).",
          f"INTERLAYER_FILE Interlayer_{N}.cfg", "INTERLAYER ON", "DENSITY_WINDOW 1.0", ""]
    if st.RES_LINES:
        L += ["# Resistance (from the stack file, not calibrated)."] + st.RES_LINES + [""]
    L += ["MAX_SEG_LEN 0", "MERGE_FRAGMENTS ON", "MIN_RUN 0.0",
          "# crossing arm factors (Arm_Study); turn off with INTERLAYER_ARM OFF or --arm=off",
          f"INTERLAYER_ARM_FILE Interlayer_Arm_{N}.cfg", "INTERLAYER_ARM ON",
          "# one crossing value per spot (a via pad on a wire end, slivers); turn off with INTERLAYER_DEDUP OFF or --dedup=off",
          "INTERLAYER_DEDUP ON",
          "# capacitance to the substrate (ground model v3, fitted on this stack's FastCap2 studies)",
          "GROUND ON", f"GROUND_V3_FILE Ground_V3_{N}.cfg",
          "# GROUND_MIRROR ON: metal past the window edge = mirror images of the window (for windows cut out of a",
          "# chip, as CapBench's); OFF for a whole chip.  Calibrate.py --ground-mirror sets it.",
          f"GROUND_MIRROR {'ON' if a.ground_mirror == 'on' else 'OFF'}"] + list(extra_lines)
    return "\n".join(L) + "\n"


def do_write(a, st, N, env):
    os.makedirs(a.out, exist_ok=True)
    say(f"== writing the tables to {a.out}")
    for table, script in TABLES:
        path = os.path.join(a.out, table.format(N=N))
        big = script == "Ground/Ground_V3_Fit.py" and a.results != "studies" and os.path.exists(os.path.join(a.results, BIG_BOX))
        r = subprocess.run([sys.executable, os.path.join(ROOT, script), "--write", path] + (["--big-box"] if big else []), env=env,
                           capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(path):
            sys.exit(f"{script} --write failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
        notes = [l for l in r.stdout.splitlines() if "incomplete" in l or "missing" in l]
        say(f"   {os.path.basename(path)}" + (f"   ({notes[0].strip()})" if notes else ""))
    lines = []
    if a.results != "studies":
        if os.path.exists(os.path.join(a.results, BIG_BOX)):
            lines += ["# Ground shielding of a long piece per section this long (um); 0 = off.", "GROUND_SECTION 3"]
        for table, script, needs, tech_lines in EXTRAS:
            lost = [n for n in needs if not os.path.exists(os.path.join(a.results, n))]
            path = os.path.join(a.out, table.format(N=N))
            if lost:
                say(f"   {os.path.basename(path)}  left out (no {', '.join(lost)}: run {script} for it)"); continue
            r = subprocess.run([sys.executable, os.path.join(ROOT, script), "--write", path], env=env, capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(path):
                sys.exit(f"{script} --write failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
            say(f"   {os.path.basename(path)}")
            lines += [l.format(N=N) for l in tech_lines]
    path = os.path.join(a.out, f"Tech_{N}.cfg")
    open(path, "w").write(tech_file(st, N, a, lines))
    say(f"   {os.path.basename(path)}  (GROUND_MIRROR {a.ground_mirror.upper()})")
    return path


# ------------------------------------------------------------------ self-check
def check_cases(st):
    """cases between the grid points: same-layer pairs (NONE: what pex uses with CAP_ENV OFF) and lone crossings"""
    C = {}
    for lay in st.CAPTABLE_LAYERS:
        W, S = st.WIDTHS[lay], st.SPACINGS[lay]
        w = round((W[1] * W[2]) ** 0.5, 4) if len(W) > 2 else round(W[0] * 1.5, 4)
        sps = [round((S[1] * S[2]) ** 0.5, 4), round((S[-3] * S[-2]) ** 0.5, 4)] if len(S) > 3 else [round(S[0] * 1.2, 4)]
        if len(st.FAR_SPACINGS) > 1:
            sps.append(round((st.FAR_SPACINGS[0] * st.FAR_SPACINGS[1]) ** 0.5, 4))
        for s in sps:
            C[f"side/{lay}/w{w:g}/s{s:g}"] = dict(kind="side", layer=lay, w=w, s=s, state="NONE")
    for lo, hi in st.INTERLAYER_PAIRS:
        wA, wB = round(3 * st.LAYERS[lo]["w"], 4), round(3 * st.LAYERS[hi]["w"], 4)
        C[f"cross/{lo}-{hi}/w{wA:g}x{wB:g}"] = dict(kind="cross", lo=lo, hi=hi, wA=wA, wB=wB)
    return C


CHECK_SETTINGS = dict(mesh=0.08, diel_mesh=0.3, margin=1.0, depth=None, tol=1e-3)   # the tables' solver settings
CROSS_L = 8.0                                                                         # crossing wires: the table's


def check_key(cid, c, L, G):
    blob = json.dumps(["CHECK1", cid, c, L, CHECK_SETTINGS, G.MEDIA, G.LAYERS, G.SUB_Z], sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def solve_check(task):
    cid, c, L = task
    import Captable_Gen as G, Fc_Cap3d
    import numpy as np
    st = types.SimpleNamespace(uniform=None, **CHECK_SETTINGS)
    t0 = time.time()
    if c["kind"] == "side":
        window, conds = G.build(c, L, st.mesh)
    else:                                        # A along x on the lower layer, B along y on the upper, over the substrate
        A, B = G.LAYERS[c["lo"]], G.LAYERS[c["hi"]]
        wA, wB, h = c["wA"], c["wB"], CROSS_L / 2
        m = min(st.mesh, min(wA, wB, A["t"], B["t"]) / 2)
        conds = {"A": [([-h, -wA / 2, A["z"]], [h, wA / 2, A["z"] + A["t"]], m)],
                 "B": [([-wB / 2, -h, B["z"]], [wB / 2, h, B["z"] + B["t"]], m)]}
        X1, X2 = -h - G.MARGIN, h + G.MARGIN
        hs = A["z"] - G.SUB_Z[1]
        gr = hs + 0.2
        conds["SUB"] = G.graded_slab((X1, X1), (X2, X2), *G.SUB_Z, (-h - gr, -h - gr, h + gr, h + gr),
                                     max(2 * m, hs / 3), max(8 * m, hs))
        window = ([X1, X1, G.SUB_Z[0]], [X2, X2, G.MEDIA[-1][2]])
    p, names, nrect = Fc_Cap3d.build_geometry(window, G.MEDIA, conds, st, cid.replace("/", "_"))
    Cm = np.array(p.solve()) * 1e-6 * 1e15
    fn = [n.split("%")[0] for n in p.conductors()]
    return dict(case=cid, L=L, AB=float(-Cm[fn.index("A"), fn.index("B")]), sec=time.time() - t0)


def pex_coupling(pex, tech, wires):
    """run pex on a DEF of the given wires [(net, layer, width, x1, y1, x2, y2)] -> coupling A-B in fF"""
    OFF = 20.0
    i = lambda v: int(round((v + OFF) * 1000))
    d = ["VERSION 5.7 ;", "DESIGN T ;", "UNITS DISTANCE MICRONS 1000 ;", "DIEAREA ( 0 0 ) ( 40000 40000 ) ;", "",
         f"SPECIALNETS {len(wires)} ;"]
    for net, layer, w, x1, y1, x2, y2 in wires:
        end = f"( {i(x2)} * )" if y1 == y2 else f"( * {i(y2)} )"
        d += [f"   - {net}", f"      + ROUTED {layer} {int(round(w * 1000))} ( {i(x1)} {i(y1)} ) {end} ;"]
    d += ["END SPECIALNETS", "", "END DESIGN", ""]
    with tempfile.TemporaryDirectory() as tmp:
        p, sx = os.path.join(tmp, "t.def"), os.path.join(tmp, "t.sampex")
        open(p, "w").write("\n".join(d))
        r = subprocess.run([pex, p, tech, sx], capture_output=True, text=True)
        if r.returncode not in (0,) or not os.path.exists(sx):
            sys.exit(f"pex failed (exit code {r.returncode}):\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
        s = json.load(open(sx))
    names = [n["name"] for n in s["nets"]]
    return sum(cc["side_fF"] + cc["overlap_fF"] for cc in s["coupling"] if {names[cc["a"]], names[cc["b"]]} == {"A", "B"})


def do_check(a, st, N, env, tech):
    import concurrent.futures as cf
    import Captable_Gen as G
    if not os.path.exists(a.pex):
        sys.exit(f"self-check: no pex binary at {a.pex} (build it: g++ -O2 -std=c++17 -o pex Pex_Test.cpp; or --pex PATH)")
    cases = check_cases(st)
    rdir = a.results if a.results != "studies" else os.path.join(ROOT, "Results", N)
    os.makedirs(rdir, exist_ok=True)
    out = os.path.join(rdir, "Self_Check.jsonl")
    done = {}
    if os.path.exists(out):
        for l in open(out):
            if l.strip():
                r = json.loads(l); done[r["key"]] = r
    lens = lambda c: (1.5, 3.0) if c["kind"] == "side" else (CROSS_L,)
    tasks = [(cid, c, L) for cid, c in cases.items() for L in lens(c) if check_key(cid, c, L, G) not in done]
    say(f"== self-check: {len(cases)} cases that are not table points, {len(tasks)} FastCap2 solves to run")
    with cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        for f in cf.as_completed([ex.submit(solve_check, t) for t in tasks]):
            r = f.result(); r["key"] = check_key(r["case"], cases[r["case"]], r["L"], G); done[r["key"]] = r
            with open(out, "a") as fo:
                fo.write(json.dumps(r) + "\n")
    rows = []
    for cid, c in cases.items():
        fc = [done[check_key(cid, c, L, G)]["AB"] for L in lens(c)]
        if c["kind"] == "side":
            w, s = c["w"], c["s"]
            px = [pex_coupling(a.pex, tech, [("A", c["layer"], w, 0, w / 2, L, w / 2),
                                             ("B", c["layer"], w, 0, 1.5 * w + s, L, 1.5 * w + s)]) for L in (1.5, 3.0)]
            rows.append((cid, "per um", (fc[1] - fc[0]) / 1.5, (px[1] - px[0]) / 1.5))
            rows.append((cid, "3 um, ends incl.", fc[1], px[1]))
        else:
            h = CROSS_L / 2
            px = pex_coupling(a.pex, tech, [("A", c["lo"], c["wA"], -h, 0, h, 0), ("B", c["hi"], c["wB"], 0, -h, 0, h)])
            rows.append((cid, "per crossing", fc[0], px))
    lines = [f"Self-check of the {st.NAME} tables ({tech}): pex vs FastCap2 on cases between the table points",
             "  side = two parallel wires, width and spacing between grid points (ENV NONE, as pex uses with CAP_ENV OFF)",
             "  cross = two lone crossing wires, 3x minimum width each (the table has 1x, 2x, 4x)",
             f"{'case':<34} {'value':<17} {'FastCap2 fF':>12} {'pex fF':>10} {'error':>8}"]
    errs = {}
    for cid, what, fc, px in rows:
        e = 100 * (px / fc - 1) if fc else float("nan")
        errs.setdefault(cid.split("/")[0] + " " + what, []).append(abs(e))
        lines.append(f"{cid:<34} {what:<17} {fc:12.5f} {px:10.5f} {e:+7.1f}%")
    lines.append("")
    for k, v in errs.items():
        lines.append(f"  {k:<24} {len(v):3d} cases   mean |error| {sum(v) / len(v):5.1f}%   max {max(v):5.1f}%")
    txt = "\n".join(lines)
    say(txt)
    open(os.path.join(rdir, "Self_Check.txt"), "w").write(txt + "\n")
    say(f"   (also in {os.path.join(rdir, 'Self_Check.txt')})")


# ------------------------------------------------------------------ cost
def do_cost(a, st, N):
    rows, tot_n, tot_s = [], 0, 0.0
    for name, script, rf in STEPS:
        path = results_file(a, script, rf)
        n = s = 0
        if os.path.exists(path):
            for l in open(path):
                if l.strip():
                    n += 1; s += json.loads(l).get("sec", 0)
        rows.append((name, n, s)); tot_n += n; tot_s += s
    say(f"== cost of the {st.NAME} tables (FastCap2 solves in the results; solver time only)")
    say(f"{'step':<24} {'solves':>7} {'CPU h':>7}")
    for name, n, s in rows:
        say(f"{name:<24} {n:>7} {s / 3600:>7.1f}")
    say(f"{'total':<24} {tot_n:>7} {tot_s / 3600:>7.1f}   (= about {tot_s / 3600 / max(1, a.jobs):.1f} h on {max(1, a.jobs)} cores)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stack", required=True, help="the stack file (Stacks/Stack_<N>.cfg)")
    ap.add_argument("--jobs", type=int, default=1, help="FastCap2 solves at a time (16 GB RAM: 3-4)")
    ap.add_argument("--ground-jobs", type=int, default=None,
                    help="solves at a time in the two ground steps (their dense cases need several GB each; default --jobs)")
    ap.add_argument("--results", default=None, help="results folder (default Results/<N>); 'studies' = the study folders")
    ap.add_argument("--out", default=None, help="where the tables and tech file go (default ../SAM_PEX/Tables/<N>)")
    ap.add_argument("--pex", default=os.path.join(os.path.dirname(ROOT), "SAM_PEX", "pex"), help="pex binary for --check")
    ap.add_argument("--ground-mirror", choices=("on", "off"), default="off",
                    help="GROUND_MIRROR in the tech file: on for windows cut out of a chip (CapBench), off for a whole chip")
    for f, h in (("--list", "what is left to solve, with a rough time"), ("--solve", "only solve"),
                 ("--write", "only write the tables + tech file"), ("--check", "only the self-check"),
                 ("--cost", "only the cost report")):
        ap.add_argument(f, action="store_true", help=h)
    ap.add_argument("--verbose", action="store_true", help="show every solve, not every 10th")
    a = ap.parse_args()
    st, N, env = setup(a)
    if a.list:
        do_list(a, st, N, env); sys.exit()
    everything = not (a.solve or a.write or a.check or a.cost)
    if a.solve or everything:
        do_solve(a, st, N, env)
    tech = os.path.join(a.out, f"Tech_{N}.cfg")
    if a.write or everything:
        tech = do_write(a, st, N, env)
    if a.check or everything:
        if not os.path.exists(tech):
            sys.exit(f"self-check: no tech file at {tech} (run --write first)")
        do_check(a, st, N, env, tech)
    if a.cost or everything:
        do_cost(a, st, N)
