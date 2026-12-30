"""The process stack every study solves on: dielectrics, substrate plate, metal layers and the study grids.

Read from a stack file (Cap_Table_Generator/Stacks/Stack_*.cfg).  Which file: the environment variable SAMPEX_STACK,
else Stacks/Stack_Capbench.cfg.  Every study imports this module (through Captable_Gen as G), so all of them see the
same stack.  The values become part of every case key, so results solved on one stack are never reused on another.

Stack file (all lengths in um, '#' starts a comment):
    NAME <text>                                  how the tables name the stack (default: the file name)
    DIELECTRIC <name> <eps_r> <z_top>            bottom to top; each layer runs from the previous z_top
    SUBSTRATE <z_bottom> <z_top>                 the grounded substrate plate
    LAYER <name> <z_bottom> <thickness> <min_spacing> <min_width>     bottom to top (the pex tech-file LAYER syntax)
    CONFORMAL <layer> <name> <eps_r> <side> <top>   a coating around every wire of <layer> (ITF IS_CONFORMAL): <side>
                                                 um on its sides, <top> um on its top, none below; several lines for
                                                 one layer nest, innermost first.  A stack without them solves
                                                 exactly as before.
    HALO <um>                                    how far pex looks sideways (default 2.0)
    HALO <layer> <um>                            that layer's own reach (pex tech file: HALO <layer> <um>); its far
                                                 rows must reach it (FAR_SPACINGS <layer> / FAR_ONLY)
    PEX_EPS_R <eps>                              the one eps_r pex uses outside the tables (default: the dielectric
                                                 stack's effective value between the lowest and highest metal)
    RSHEET <layer> <ohm/sq>, CUT_R <cut> <ohm>   copied into the tech file as they are (resistance is not calibrated)
  study grids (optional; defaults below are worked out from each layer's minimum width and spacing):
    CAPTABLE_LAYERS <layer> ...                  layers with a full same-layer captable
    SKIPLAYER_PAIRS <lower>-<upper> ...          layer pairs 2-3 apart for Skip_Layer_Study (sparse layouts; default none)
    SPACINGS <layer> <um> ...                    same-layer spacing grid
    WIDTHS <layer> <um> ...                      same-layer width grid
    FAR_SPACINGS <um> ...                        extra far spacings for every CAPTABLE layer
    FAR_SPACINGS <layer> <um> ...                more far spacings for one CAPTABLE layer
    FAR_LENGTHS <a> <b>                          far rows wider than HALO: per-um from lines a x and b x the spacing long
                                                 (short lines underestimate there), plus a short-run factor table
    FAR_RUNS <ratio> ...                         ... at these run / spacing ratios (and at a, b): captable RUNFACTOR
    FAR_MESH <metal> <dielectric>                those rows' panel sizes as a fraction of the spacing (default
                                                 0.025 0.1; never finer than the study's own mesh)
    FAR_ONLY <layer> <um> ...                    a layer solved only at these spacings (wide-rule top layers)
    INTERLAYER_PAIRS <lower>-<upper> ...         layer pairs with crossing / parallel tables
    END_LAYERS <layer> ...                       layers with the line-end study
    GROUND_LAYERS <layer> ...                    layers with the ground studies and fit
    GROUND_BORROW <layer> <from>                 a layer without ground studies uses another layer's fit
"""
import os


class Media(list):
    """the DIELECTRIC layers [(name, eps_r, z_top), ...]; .coats = {layer: (z_bottom, z_top, [(name, eps_r, side,
    top), ...])} with side / top summed from the wire outward (what Fc_Cap3d.build_geometry needs to place them)"""
    coats = None

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_FILE = os.path.join(ROOT, "Stacks", "Stack_Capbench.cfg")


class Stack:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.MEDIA, self.SUB_Z, self.LAYERS = Media(), None, {}
        self.SKIPLAYER_PAIRS = ()
        self.CONFORMAL = {}                           # CONFORMAL <layer> <name> <eps> <side> <top>, innermost first
        self.HALO = 2.0
        self.NAME, self.PEX_EPS_R, self.RES_LINES = None, None, []
        self.SPACINGS, self.WIDTHS, self.FAR_ONLY, self.GROUND_BORROW = {}, {}, {}, {}
        self.HALO_LAYER, self.FAR_LAYER = {}, {}      # HALO <layer> <um>; FAR_SPACINGS <layer> <um> ...
        self.FAR_LENGTHS, self.FAR_RUNS, self.FAR_MESH = None, [], (0.025, 0.1)
        self.CAPTABLE_LAYERS = self.FAR_SPACINGS = self.INTERLAYER_PAIRS = self.END_LAYERS = self.GROUND_LAYERS = None
        self._read()
        self._defaults()
        self._check()

    # ------------------------------------------------------------------ reading
    def _read(self):
        def num(x, what):
            try:
                return float(x)
            except ValueError:
                fail(f"{what}: '{x}' is not a number")

        def fail(msg):
            raise SystemExit(f"error: {self.path}:{lineno}: {msg}")

        lineno = 0
        for line in open(self.path):
            lineno += 1
            f = line.split("#", 1)[0].split()
            if not f:
                continue
            k, a = f[0].upper(), f[1:]
            if k == "DIELECTRIC":
                if len(a) != 3: fail("expected: DIELECTRIC <name> <eps_r> <z_top>")
                self.MEDIA.append((a[0], num(a[1], "eps_r"), num(a[2], "z_top")))
            elif k == "SUBSTRATE":
                if len(a) != 2: fail("expected: SUBSTRATE <z_bottom> <z_top>")
                self.SUB_Z = (num(a[0], "z_bottom"), num(a[1], "z_top"))
            elif k == "LAYER":
                if len(a) != 5: fail("expected: LAYER <name> <z_bottom> <thickness> <min_spacing> <min_width>")
                if a[0] in self.LAYERS: fail(f"layer {a[0]} given twice")
                self.LAYERS[a[0]] = dict(z=num(a[1], "z_bottom"), t=num(a[2], "thickness"), w=num(a[4], "min_width"),
                                         s=num(a[3], "min_spacing"))
            elif k == "SKIPLAYER_PAIRS":
                pairs = []
                for p in a:
                    if p.count("-") != 1: fail(f"SKIPLAYER_PAIRS: '{p}' is not <lower>-<upper>")
                    pairs.append(tuple(p.split("-")))
                self.SKIPLAYER_PAIRS = tuple(pairs)
            elif k == "CONFORMAL":
                if len(a) != 5: fail("expected: CONFORMAL <layer> <name> <eps_r> <side> <top>")
                self.CONFORMAL.setdefault(a[0], []).append(
                    [a[1], num(a[2], "eps_r"), num(a[3], "side"), num(a[4], "top")])
            elif k == "NAME":
                if not a: fail("expected: NAME <text>")
                self.NAME = " ".join(a)
            elif k == "PEX_EPS_R":
                if len(a) != 1: fail("expected: PEX_EPS_R <eps>")
                self.PEX_EPS_R = num(a[0], "PEX_EPS_R")
            elif k in ("RSHEET", "CUT_R"):
                if len(a) != 2: fail(f"expected: {k} <name> <value>")
                num(a[1], k); self.RES_LINES.append(f"{k} {a[0]} {a[1]}")
            elif k == "HALO":
                if len(a) == 1:
                    self.HALO = num(a[0], "HALO")
                elif len(a) == 2:
                    self.HALO_LAYER[a[0]] = num(a[1], "HALO")
                else:
                    fail("expected: HALO <um>  or  HALO <layer> <um>")
            elif k in ("SPACINGS", "WIDTHS", "FAR_ONLY"):
                if len(a) < 2: fail(f"expected: {k} <layer> <um> ...")
                getattr(self, k)[a[0]] = [num(x, k) for x in a[1:]]
            elif k in ("CAPTABLE_LAYERS", "END_LAYERS", "GROUND_LAYERS"):
                setattr(self, k, list(a))
            elif k == "FAR_SPACINGS":
                if a and a[0] in self.LAYERS:
                    if len(a) < 2: fail("expected: FAR_SPACINGS <layer> <um> ...")
                    self.FAR_LAYER[a[0]] = [num(x, k) for x in a[1:]]
                else:
                    self.FAR_SPACINGS = [num(x, k) for x in a]
            elif k == "FAR_LENGTHS":
                if len(a) != 2: fail("expected: FAR_LENGTHS <a> <b>  (multiples of the spacing)")
                self.FAR_LENGTHS = (num(a[0], k), num(a[1], k))
                if not 0 < self.FAR_LENGTHS[0] < self.FAR_LENGTHS[1]: fail("FAR_LENGTHS: need 0 < a < b")
            elif k == "FAR_MESH":
                if len(a) != 2: fail("expected: FAR_MESH <metal> <dielectric>  (panel size as a fraction of the spacing)")
                self.FAR_MESH = (num(a[0], k), num(a[1], k))
            elif k == "FAR_RUNS":
                self.FAR_RUNS = sorted(num(x, k) for x in a)
            elif k == "INTERLAYER_PAIRS":
                pairs = []
                for p in a:
                    if p.count("-") != 1: fail(f"INTERLAYER_PAIRS: '{p}' is not <lower>-<upper>")
                    pairs.append(tuple(p.split("-")))
                self.INTERLAYER_PAIRS = tuple(pairs)
            elif k == "GROUND_BORROW":
                if len(a) != 2: fail("expected: GROUND_BORROW <layer> <from>")
                self.GROUND_BORROW[a[0]] = a[1]
            else:
                fail(f"unknown keyword '{f[0]}'")
        self.ORDER = list(self.LAYERS)
        if self.CONFORMAL:
            coats = {}
            for n, cl in self.CONFORMAL.items():
                if n not in self.LAYERS: fail(f"CONFORMAL: unknown layer '{n}' (give its LAYER line first)")
                if any(c[1] <= 0 or c[2] < 0 or c[3] < 0 for c in cl): fail(f"CONFORMAL {n}: eps_r > 0, side and top >= 0")
                L, side, top, sh = self.LAYERS[n], 0.0, 0.0, []
                for name, eps, sd, tp in cl:
                    if sd == 0 and tp == 0:
                        continue
                    side += sd; top += tp
                    sh.append((name, eps, round(side, 9), round(top, 9)))
                coats[n] = (L["z"], L["z"] + L["t"], sh)
                L["coat"] = [list(c) for c in cl]      # part of every case key: a coated stack never reuses results
            self.MEDIA.coats = coats

    # ------------------------------------------------------------------ defaults for a new stack
    def _defaults(self):
        H = self.HALO
        if self.NAME is None:
            self.NAME = os.path.splitext(os.path.basename(self.path))[0].replace("Stack_", "")
        if self.PEX_EPS_R is None and self.LAYERS and self.MEDIA:   # series (harmonic) mean over the metal span
            lo = min(L["z"] for L in self.LAYERS.values()); hi = max(L["z"] + L["t"] for L in self.LAYERS.values())
            z0, inv = lo, 0.0
            for _, eps, zt in self.MEDIA:
                z1 = min(zt, hi)
                if z1 > z0:
                    inv += (z1 - z0) / eps; z0 = z1
            self.PEX_EPS_R = round((hi - lo) / inv, 3) if inv > 0 else 3.9
        if self.CAPTABLE_LAYERS is None:          # every layer whose minimum spacing leaves room for a grid within HALO
            self.CAPTABLE_LAYERS = [n for n, L in self.LAYERS.items() if 2 * L["s"] < H]
        for n in self.CAPTABLE_LAYERS:
            s, w = self.LAYERS[n]["s"], self.LAYERS[n]["w"]
            if n not in self.SPACINGS:            # 1, 1.25, 1.5, 2, 3, 4, 5 x minimum spacing, ending at HALO / 2
                sp = [round(s * m, 6) for m in (1, 1.25, 1.5, 2, 3, 4, 5) if s * m <= H / 2 + 1e-9]
                self.SPACINGS[n] = sp + ([round(H / 2, 6)] if sp[-1] < H / 2 - 1e-9 else [])
            if n not in self.WIDTHS:              # 1, 2, 4, 8 x minimum width
                self.WIDTHS[n] = [round(w * m, 6) for m in (1, 2, 4, 8)]
        if self.FAR_SPACINGS is None:
            self.FAR_SPACINGS = [round(0.75 * H, 6), H]
        for n, L in self.LAYERS.items():          # a wide-rule layer: only its minimum spacing and HALO
            if n not in self.CAPTABLE_LAYERS and n not in self.FAR_ONLY and L["s"] <= H:
                self.FAR_ONLY[n] = sorted({L["s"], H})
        for n in self.FAR_ONLY:
            if n not in self.WIDTHS:
                self.WIDTHS[n] = [self.LAYERS[n]["w"], round(2 * self.LAYERS[n]["w"], 6)]
        if self.INTERLAYER_PAIRS is None:         # neighbouring layers that both have a captable
            o = [n for n in self.ORDER if n in self.CAPTABLE_LAYERS]
            self.INTERLAYER_PAIRS = tuple((o[i], o[i + 1]) for i in range(len(o) - 1)
                                          if self.ORDER.index(o[i + 1]) == self.ORDER.index(o[i]) + 1)
        if self.END_LAYERS is None:
            self.END_LAYERS = list(self.CAPTABLE_LAYERS)
        if self.GROUND_LAYERS is None:            # all but the top two layers (far from the substrate: little ground)
            self.GROUND_LAYERS = self.ORDER[:max(1, len(self.ORDER) - 2)]
        for n in self.ORDER:                      # the others use the nearest studied layer below
            if n not in self.GROUND_LAYERS and n not in self.GROUND_BORROW:
                below = [g for g in self.ORDER[:self.ORDER.index(n)] if g in self.GROUND_LAYERS]
                self.GROUND_BORROW[n] = below[-1] if below else self.GROUND_LAYERS[0]

    def _check(self):
        def bad(msg):
            raise SystemExit(f"error: {self.path}: {msg}")
        if not self.MEDIA: bad("no DIELECTRIC lines")
        if not self.SUB_Z: bad("no SUBSTRATE line")
        if not self.LAYERS: bad("no LAYER lines")
        z = [m[2] for m in self.MEDIA]
        if any(b <= a for a, b in zip(z, z[1:])): bad("DIELECTRIC z_top must increase from bottom to top")
        prev = None
        for n, L in self.LAYERS.items():
            if L["t"] <= 0 or L["w"] <= 0 or L["s"] <= 0: bad(f"layer {n}: thickness, width and spacing must be > 0")
            if L["z"] < self.SUB_Z[1]: bad(f"layer {n} starts below the substrate's top")
            if L["z"] + L["t"] > z[-1]: bad(f"layer {n} reaches above the top dielectric (z_top {z[-1]:g})")
            if prev and L["z"] < prev[1]["z"] + prev[1]["t"]: bad(f"layer {n} overlaps layer {prev[0]} below it")
            prev = (n, L)
        names = set(self.LAYERS)
        for k in ("CAPTABLE_LAYERS", "END_LAYERS", "GROUND_LAYERS"):
            for n in getattr(self, k):
                if n not in names: bad(f"{k}: unknown layer '{n}'")
        for k in ("SPACINGS", "WIDTHS", "FAR_ONLY", "GROUND_BORROW", "HALO_LAYER", "FAR_LAYER"):
            for n in getattr(self, k):
                if n not in names: bad(f"{k}: unknown layer '{n}'")
        for lo, hi in self.INTERLAYER_PAIRS:
            if lo not in names or hi not in names: bad(f"INTERLAYER_PAIRS: unknown layer in {lo}-{hi}")
            if self.ORDER.index(hi) != self.ORDER.index(lo) + 1: bad(f"INTERLAYER_PAIRS: {lo}-{hi} are not neighbours")
        for lo, hi in self.SKIPLAYER_PAIRS:
            if lo not in names or hi not in names: bad(f"SKIPLAYER_PAIRS: unknown layer in {lo}-{hi}")
            elif self.ORDER.index(hi) - self.ORDER.index(lo) not in (2, 3): bad(f"SKIPLAYER_PAIRS: {lo}-{hi} are not 2 or 3 layers apart")
        for n in self.GROUND_LAYERS:              # the ground studies fill the layer above the target wire
            if n == self.ORDER[-1]: bad(f"GROUND_LAYERS: {n} is the top layer (the ground studies need a layer above)")
        for n in self.CAPTABLE_LAYERS:
            if n not in self.SPACINGS or n not in self.WIDTHS: bad(f"CAPTABLE layer {n} has no SPACINGS / WIDTHS")
        for n, h in self.HALO_LAYER.items():      # the layer's rows must reach its HALO (pex gives 0 past the last row)
            rows = self.FAR_ONLY.get(n) or (self.SPACINGS.get(n, []) + self.far_spacings(n) if n in self.CAPTABLE_LAYERS else [])
            if not rows or max(rows) < h - 1e-9: bad(f"HALO {n} {h:g}: its widest row is {max(rows) if rows else 0:g} um")
        for n in self.FAR_LAYER:
            if n not in self.CAPTABLE_LAYERS: bad(f"FAR_SPACINGS {n}: {n} is not a CAPTABLE layer (use FAR_ONLY)")
        for n, src in self.GROUND_BORROW.items():
            if src not in self.GROUND_LAYERS: bad(f"GROUND_BORROW {n} {src}: {src} is not in GROUND_LAYERS")

    def far_spacings(self, layer):
        """the far rows of a CAPTABLE layer: FAR_SPACINGS plus its own FAR_SPACINGS <layer> line"""
        return sorted(set(self.FAR_SPACINGS) | set(self.FAR_LAYER.get(layer, [])))

    def far_long(self, spacing):
        """a row solved with long lines (FAR_LENGTHS) and given a short-run factor: wider than HALO"""
        return self.FAR_LENGTHS is not None and spacing > self.HALO + 1e-9

    def halo_of(self, layer):
        return self.HALO_LAYER.get(layer, self.HALO)

    def states_for(self, layer):
        """same-layer vertical states that exist for a layer (nothing below the bottom layer, nothing above the top)"""
        i = self.ORDER.index(layer)
        st = ["NONE"]
        if i > 0:
            st.append("BELOW")
        if i < len(self.ORDER) - 1:
            st.append("ABOVE")
        if 0 < i < len(self.ORDER) - 1:
            st.append("BOTH")
        return st

    def describe(self):
        out = [f"stack {self.NAME}  ({self.path})",
               f"  substrate z {self.SUB_Z[0]:g} .. {self.SUB_Z[1]:g};  {len(self.MEDIA)} dielectric layers up to z {self.MEDIA[-1][2]:g};  HALO {self.HALO:g};  pex EPS_R {self.PEX_EPS_R:g}"]
        for n, L in self.LAYERS.items():
            tags = [t for t, ok in (("captable", n in self.CAPTABLE_LAYERS), ("far-only", n in self.FAR_ONLY),
                                    ("ends", n in self.END_LAYERS), ("ground", n in self.GROUND_LAYERS)) if ok]
            if n in self.GROUND_BORROW:
                tags.append(f"ground from {self.GROUND_BORROW[n]}")
            out.append(f"  {n:<6} z {L['z']:<8g} t {L['t']:<6g} min w {L['w']:<5g} min s {L['s']:<5g}  {', '.join(tags)}")
            for name, eps, sd, tp in self.CONFORMAL.get(n, []):
                out.append(f"         coating {name}: eps_r {eps:g}, side {sd:g}, top {tp:g}")
        out.append("  crossing / parallel pairs: " + " ".join(f"{a}-{b}" for a, b in self.INTERLAYER_PAIRS))
        return "\n".join(out)


def active_file():
    return os.environ.get("SAMPEX_STACK") or DEFAULT_FILE


ACTIVE = Stack(active_file())

# Where the studies keep their results (.jsonl, summaries).  Unset: next to each script (the CapBench results, as
# before).  Calibrate.py sets SAMPEX_RESULTS to one folder per stack, so stacks never share a results file.
RESULTS = os.environ.get("SAMPEX_RESULTS") or None


def result_path(name, here):
    """a study's results file: in $SAMPEX_RESULTS if set, else in the study's own folder (here)"""
    return os.path.join(RESULTS, name) if RESULTS else os.path.join(here, name)


def skip_file():
    """Stacks/Stack_X.cfg -> Stacks/Stack_X_Skip.txt"""
    return os.path.splitext(ACTIVE.path)[0] + "_Skip.txt"


def skip_list():
    """cases never to solve: one case name per line in the stack's skip file (Stacks/Stack_X_Skip.txt), e.g. a solve
    that runs out of memory.  The tables are then made without them, as the studies' summaries show."""
    p = skip_file()
    if not os.path.exists(p):
        return set()
    return {l.split("#", 1)[0].strip() for l in open(p)} - {""}


def pending(tasks, name_of):
    """the shared end of every study's task list: drop skipped cases; with SAMPEX_PENDING=1 in the environment
    print how many solves are left and stop (Calibrate.py --list)"""
    skip = skip_list()
    tasks = [t for t in tasks if name_of(t) not in skip]
    if os.environ.get("SAMPEX_PENDING"):
        print(f"PENDING {len(tasks)}")
        raise SystemExit(0)
    return tasks

if __name__ == "__main__":
    import sys
    print((Stack(sys.argv[1]) if len(sys.argv) > 1 else ACTIVE).describe())