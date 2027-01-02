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
| `Stacks/` | Stack files (`Stack_<N>.cfg`) and their skip lists (`Stack_<N>_Skip.txt`). `Stack_Capbench.cfg`: the CapBench windows' stack (the current tables). `Stack_Sky130.cfg`: the real SkyWater stack, made from OpenROAD's `sky130.itf`, with its conformal coatings |
| `Solver_Setup/` | `Stack.py` (reads the stack file), FastCap2 setup (`Fc_Cap3d.py`, `Fc_Helpers.py`), `Install_Fastcap2.sh`, `Patch_Fastcap2.py`, `Itf_To_Stack.py` (an ITF file to a stack file, layers placed as OpenROAD's field solver places them) |
| `Same_Layer/` | Same-layer coupling: `Captable_Gen.py`, `Captable_Far.py`, `Outer_Study.py` (metal on the wires' outer sides, the `SAMELAYER_OUTER` table) (and `Width_Study.py`, a research study) |
| `Crossings/` | Adjacent layers: `Interlayer_Gen.py`, `Arm_Study.py`; extra studies for V2, run by hand: `Third_Layer_Study.py` and `Third_Layer_Env_Study.py` (metal below / above a crossing, the `INTERLAYER_THIRD` table) and `Long_Arm_Study.py` (wires longer than 8 µm, the `INTERLAYER_LONGARM` table). `Calibrate.py --write` includes them when their results are there. Research studies: `Interlayer_Study.py`, `Skip_Layer_Study.py`, `Near_Miss_Study.py` |
| `Line_Ends/` | Ends of same-layer stretches: `End_Study.py`, `End_Env_Study.py`, `End_Combo_Study.py` |
| `Ground/` | Ground: `Ground_Density_Study.py`, `Ground_Gap_Study.py`, `Ground_Shape.py`, `Ground_V3_Fit.py`, `Ground_Lone_Study.py` (lone wires over width and length; `--add-to` writes the `LONE` rows for `GROUND_LONE`), `Ground_Iso_Big.py` (isolated wires with a big substrate plate, for `Ground_V3_Fit.py --big-box`) |
| `Validation/` | Checks against FastCap2 and RWCap; `Check_Tables.py` rebuilds the tables from the results and compares; `Window_Vs_Fc.py` checks pex against FastCap2 on windows cut out of a whole-chip DEF; `Fsv_Run.cpp` builds OpenROAD's field solver (fsv) on its own, without Bazel, to solve the same geometry as FastCap2; `Window_Vs_Fsv.py` checks pex's SPEF against fsv net by net on a routed chip (the measures OpenROAD's pex is scored with) |

Each study keeps its results next to it (`*.jsonl`, one line per FastCap2 solve). These are the CapBench Sky130HD
results the current tables were made from, so the tables can be rebuilt without solving anything.
Calibrating another stack puts its results in `Results/<N>/` instead.

Conformal coatings (`CONFORMAL` lines in a stack file, from ITF `IS_CONFORMAL` dielectrics) are solved as thin
dielectric shells around each wire of their layer. Checked against OpenROAD's field solver on two met1 wires at
0.14 um (sky130 ITF): the coating lowers their coupling by 8.0% in FastCap2 and 8.2% in fsv, and FastCap2 stays within
about 1.5% of fsv with and without it. A stack without `CONFORMAL` lines solves exactly as before.
