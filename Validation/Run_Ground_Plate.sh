#!/usr/bin/env bash
# Ground step 1 (overnight): substrate capacitance per net vs substrate plate size, on CapBench windows (FastCap2).
#   a) plate = window, +5, +10, +20 um, nothing around the window
#   b) window surrounded by 8 mirror copies of itself (realistic metal past the edge), plate +5.4 / +10 / +15 um
# Order: the 5 main windows first (both parts), then 10 more windows for better statistics.
# Low-detail mesh (on W1 it gives the same substrate share as full detail: 3.72% vs 3.74%).
# Resumable: results already in Ground_Plate_Study.jsonl are skipped; Ctrl-C and rerun continues.
# Memory: mirror solves need ~2-3 GB each.  16 GB machine: JOBS=4, MJOBS=2 (raise MJOBS to 3 only if nothing else runs).
#
# Copy Ground_Plate_Study.py into Cap_Table_Generator, then start it so it survives closing the terminal:
#     nohup bash Run_Ground_Plate.sh > ground_plate_run.log 2>&1 &
# Progress:  tail -f ground_plate_run.log      Count of finished solves:  wc -l Cap_Table_Generator/Ground_Plate_Study.jsonl
set -uo pipefail
GEN=/home/stavan/PEX_Tool/Cap_Table_Generator
PEX=/home/stavan/PEX_Tool/SAM_PEX
CB=/home/stavan/PEX_Tool/Capbench/small
MAIN=W0,W1,W10,W100,W1000
MORE=W133,W245,W279,W527,W783,W926,W973
JOBS=10
MJOBS=2
C="--dir $CB --mesh 0.3 --diel-mesh 1.0 --mirror-mesh 0.3"
cd "$GEN/Validation"
for WIN in $MAIN $MORE; do
    echo "== $(date +%H:%M) windows $WIN: plate sizes"
    python3 Ground_Plate_Study.py $WIN $C --margins 0,5,10,20 --jobs $JOBS
    echo "== $(date +%H:%M) windows $WIN: mirror copies"
    python3 Ground_Plate_Study.py $WIN $C --margins 5.4,10,15 --mirror --jobs $MJOBS
    python3 Ground_Plate_Study.py --summary --dir $CB --pex $PEX/Tools > /dev/null
    python3 Ground_Plate_Study.py --summary --mirror --dir $CB --pex $PEX/Tools > /dev/null
done
echo
echo "== $(date +%H:%M) done.  send: $GEN/Validation/Ground_Plate_Study.jsonl  $GEN/Validation/Ground_Plate_Study_Summary.txt  $GEN/Validation/Ground_Plate_Study_Mirror_Summary.txt"