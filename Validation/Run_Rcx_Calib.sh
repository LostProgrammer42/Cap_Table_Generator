#!/usr/bin/env bash
# OpenRCX calibration on CapBench's stack, step 1 of 2 (your machine): solve OpenRCX's own test patterns in FastCap2.
# 854 patterns x 2 lengths = 1,708 solves, ~12 core-hours (about 1.5-2 h with 8 jobs).  Resumable: Ctrl-C and rerun.
# Copy first into Cap_Table_Generator: Rcx_Fc_Study.py and Rcx_Patterns.def.gz (OpenRCX's bench_wires layout).
# Needs only Python + FastCap2 (no OpenROAD).  Step 2 (OpenROAD: build the deck, run it on CapBench) is done by Claude.
set -euo pipefail
GEN=/home/stavan/PEX_Tool/Cap_Table_Generator
JOBS=3
cd "$GEN/Validation"
python3 Rcx_Fc_Study.py --def Rcx_Patterns.def.gz --jobs $JOBS
echo
echo "send: $GEN/Validation/Rcx_Fc_Study.jsonl"