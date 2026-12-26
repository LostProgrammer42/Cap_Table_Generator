# Cap_Table_Generator

The FastCap2 studies behind SAMPEX's tables, and `Calibrate.py`, which makes a full set of tables for any process
stack. How to use it is in the SAMPEX README (section "Calibration"); this file only lists what is here.

This folder must sit next to `SAM_PEX` (the scripts find `../SAM_PEX/Tools` and write to `../SAM_PEX/Tables`):

```
PEX_Tool/
  SAM_PEX/
  Cap_Table_Generator/
```

| Folder / file | What is in it |
|---|---|
| `Calibrate.py` | One command: stack file in, every pex table and a tech file out |
| `Stacks/` | Stack files (`Stack_<N>.cfg`) and their skip lists (`Stack_<N>_Skip.txt`) |
| `Solver_Setup/` | `Stack.py` (reads the stack file), FastCap2 setup (`Fc_Cap3d.py`, `Fc_Helpers.py`), `Install_Fastcap2.sh`, `Patch_Fastcap2.py` |
| `Same_Layer/` | Same-layer coupling: `Captable_Gen.py`, `Captable_Far.py` (and `Width_Study.py`, a research study) |
| `Crossings/` | Adjacent layers: `Interlayer_Gen.py`, `Arm_Study.py` (and `Interlayer_Study.py`, a research study) |
| `Line_Ends/` | Ends of same-layer stretches: `End_Study.py`, `End_Env_Study.py`, `End_Combo_Study.py` |
| `Ground/` | Ground: `Ground_Density_Study.py`, `Ground_Gap_Study.py`, `Ground_Shape.py`, `Ground_V3_Fit.py` |
| `Validation/` | Checks against FastCap2 and RWCap; `Check_Tables.py` rebuilds the tables from the results and compares |

Sparse layouts (Dec 2026, used only by a stack that asks for them, e.g. `Stacks/Stack_Capbench_Far.cfg`):
`Same_Layer/Far_Env_Study.py` (far same-layer rows vs the metal 1-3 layers below / 1-2 above), `Crossings/Skip_Layer_Study.py`
(coupling between layers 2-3 apart), `Validation/Window_Vs_Fc.py` (pex vs FastCap2 on windows cut out of a whole-chip DEF).
New stack lines: `HALO <layer> <um>`, `FAR_SPACINGS <layer> <um> ...`, `FAR_LENGTHS <a> <b>`, `FAR_RUNS ...`, `FAR_MESH`,
`SKIPLAYER_PAIRS <lower>-<upper> ...` (documented at the top of `Solver_Setup/Stack.py`).

Each study keeps its results next to it (`*.jsonl`, one line per FastCap2 solve). These are the CapBench Sky130HD
results the current tables were made from, so the tables can be rebuilt without solving anything.
Calibrating another stack puts its results in `Results/<N>/` instead.