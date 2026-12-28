#!/bin/bash
# Keeps a calibration going until it finishes: after a failure (most often running out of memory) it waits a minute
# and reruns Calibrate.py, which skips every finished solve, with one ground job fewer each time (never below 1).
# Gives up after MAX_TRIES failures, so an error that is not about memory does not loop for ever.
#
#   bash Run_Calib.sh <stack file> [jobs 24] [ground jobs 4] [log ~/calib.log]
#
# Run it outside your login session, so it survives the session being killed (tmux goes with it):
#   sudo systemd-run --unit=calib --uid=ubuntu --gid=ubuntu --setenv=HOME=/home/ubuntu \
#        /bin/bash /home/ubuntu/PEX_Tool/Cap_Table_Generator/Run_Calib.sh Stacks/Stack_Sky130.cfg 24 4 /home/ubuntu/calib_sky130.log
# Ground steps on a coated stack: add --setenv=SAMPEX_COAT_NEAR=2 to coat only the wires within 2 um of the target
# (matched coating every wire within 0.3-0.9%, at about a third of the time and memory).
# Watch:  tail -f /home/ubuntu/calib_sky130.log        Status: systemctl status calib        Stop: sudo systemctl stop calib
STACK=${1:?give the stack file, e.g. Stacks/Stack_Sky130.cfg}
JOBS=${2:-24}
GJ=${3:-4}
LOG=${4:-$HOME/calib.log}
MAX_TRIES=${MAX_TRIES:-20}
PY=${SAMPEX_PY:-$HOME/sampex_env/bin/python3}
[ -x "$PY" ] || PY=python3
cd "$(dirname "$(readlink -f "$0")")" || exit 1

for try in $(seq 1 "$MAX_TRIES"); do
  echo "=== $(date '+%F %T') Run_Calib try $try: --jobs $JOBS --ground-jobs $GJ" >> "$LOG"
  "$PY" -u Calibrate.py --stack "$STACK" --jobs "$JOBS" --ground-jobs "$GJ" >> "$LOG" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "=== $(date '+%F %T') Run_Calib: finished" >> "$LOG"
    exit 0
  fi
  echo "=== $(date '+%F %T') Run_Calib: Calibrate stopped (exit $rc); rerunning in 60 s" >> "$LOG"
  [ "$GJ" -gt 1 ] && GJ=$((GJ - 1))
  sleep 60
done
echo "=== $(date '+%F %T') Run_Calib: gave up after $MAX_TRIES tries" >> "$LOG"
exit 1