#!/usr/bin/env bash
# Ground step 2: the cut-out ladder.  20 nets x 4 stages (net alone / + same-layer metal / + metal below / full window),
# each with mirror copies around and plate +10 um, solved in FastCap2; pex's ground model runs on the same geometry.
# Needs: Ground_Ladder_Study.py + Ground_Plate_Study.py + Fc_Cap3d.py + Captable_Gen.py in Cap_Table_Generator,
#        Ground_Plate_Study.jsonl (step 1 results) there too, and the pex binary + tech file in SAM_PEX.
# Part 1 = a one-net trial (4 solves) so you can see the time per stage; part 2 = the rest.  Resumable.
# Start:  nohup bash Run_Ground_Ladder.sh > ground_ladder_run.log 2>&1 &      Watch:  tail -f ground_ladder_run.log
set -uo pipefail
GEN=/home/stavan/PEX_Tool/Cap_Table_Generator
PEX=/home/stavan/PEX_Tool/SAM_PEX
CB=/home/stavan/PEX_Tool/Capbench/small
JOBS=3
O="--dir $CB --ref $GEN/Validation/Ground_Plate_Study.jsonl --pex $PEX/pex --tech $PEX/Tables/Tech_Capbench.cfg"
cd "$GEN/Validation"
python3 Ground_Ladder_Study.py $O --list
echo "== $(date +%H:%M) trial: first net, 4 stages"
python3 Ground_Ladder_Study.py $O --nets 1 --jobs $JOBS
echo "== $(date +%H:%M) all 20 nets"
python3 Ground_Ladder_Study.py $O --jobs $JOBS
python3 Ground_Ladder_Study.py $O --summary > /dev/null
echo "== $(date +%H:%M) done.  send: $GEN/Validation/Ground_Ladder_Study.jsonl  $GEN/Validation/Ground_Ladder_Study_Summary.txt"