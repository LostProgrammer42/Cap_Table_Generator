#!/bin/bash
# Run the near-miss study (Dec 31), with ntfy notifications:
#   Crossings/Near_Miss_Study.py   coupling between adjacent-layer wires that do not overlap (tip / side, d 0.15-2.4 um),
#                                  open, random fill that may lie in the gap, and fill with the gap kept empty (720 solves)
#   nohup bash ~/PEX_Tool/Cap_Table_Generator/Crossings/Run_Near_Miss.sh > ~/near_miss.log 2>&1 &
# Results: Results/Sky130/Near_Miss_Study.jsonl (restart-safe).  Log: Results/Sky130/Logs/Near_Miss_Study.log.
# Two phases, so the light cases run many at a time:
#   1. open and fill 0.05 (240 solves), GB_LIGHT (5) per case   -- measured: open 1.5 GB; fill 0.05 not measured (0.1 was 5.2 GB)
#   2. fill 0.1 / 0.2 and clear-gap 0.2 (480 solves), GB_NEAR (14) per case -- fill 0.2 ran out above 6.3 GB on the 7 GB
#      workspace, so 14 is a guess with room
# Each solve took 190-250 s on one core here (open and fill 0.1).
#
# How many cases run at once: from the memory available when it starts, divided by GB_NEAR, at most the number of
# cores.  JOBS sets it by hand.
# Guards (each sends a notification):
#   - a solver process killed for lack of memory: the study is stopped and the script ends ("FAILED"); finished solves are kept
#   - no new solve for STALL minutes (default 90): one warning, the run goes on
#   - the script itself ends for any reason, also if it is killed: "run script ended"
# Other settings by environment: PY, TOPIC, EVERY (progress note every EVERY solves, default 40).
set -u
CTG="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/sampex_env/bin/python3}"
TOPIC="${TOPIC:-sampex-stavan-7391}"
EVERY="${EVERY:-40}"
STALL="${STALL:-90}"
GB_NEAR="${GB_NEAR:-14}"; GB_LIGHT="${GB_LIGHT:-5}"
POLL="${POLL:-60}"                                  # seconds between checks (tests only change it)
OOMCMD="${OOMCMD:-sudo -n dmesg}"                   # kernel log, for the out-of-memory check
export SAMPEX_STACK="$CTG/Stacks/Stack_Sky130.cfg"
export SAMPEX_RESULTS="$CTG/Results/Sky130"
LOGS="$SAMPEX_RESULTS/Logs"
mkdir -p "$LOGS"
cd "$CTG" || exit 1

note() {   # note TITLE  (message on stdin); retried if ntfy refuses (it limits bursts: HTTP 429)
    local msg code i
    msg=$(cat)
    for i in 1 2 3 4 5; do
        code=$(printf '%s' "$msg" | curl -s -m 20 -H "Title: $1" --data-binary @- -o /dev/null -w "%{http_code}" "https://ntfy.sh/$TOPIC")
        [ "$code" = "200" ] && return 0
        sleep $((i * 10))
    done
    echo "ntfy: could not send '$1' (last HTTP code $code)" >&2
}

# the script's own watcher: a separate small process that reports when this script ends, however it ends
MAIN=$$
( trap '' HUP
  while kill -0 "$MAIN" 2> /dev/null; do sleep "$POLL"; done
  { echo "Run_Near_Miss.sh ended ($(date)). Last lines of $HOME/near_miss.log:"; tail -3 "$HOME/near_miss.log" 2> /dev/null; } | note "run script ended"
) &

oom_kills() { $OOMCMD 2> /dev/null | grep -c "Killed process"; }

jobs_for() {   # jobs_for GB_PER_CASE  -> how many cases fit in the memory available now (1 .. cores)
    local avail cores j
    avail=$(free -g | awk '/^Mem:/ {print $7}')
    cores=$(nproc)
    j=$(( avail / $1 ))
    [ "$j" -lt 1 ] && j=1
    [ "$j" -gt "$cores" ] && j=$cores
    echo "$j"
}

stop_tree() {  # stop a study and its solver processes
    pkill -P "$1" 2> /dev/null; kill "$1" 2> /dev/null; sleep 5; pkill -9 -P "$1" 2> /dev/null; kill -9 "$1" 2> /dev/null
}

run() {    # run NAME LOG JOBS script args...
    local name="$1" log="$2" jobs="$3"; shift 3
    local oom0 n last=0 idle=0 warned=0 prev=-1
    oom0=$(oom_kills)
    echo "$name: starting, $jobs at a time ($(free -g | awk '/^Mem:/ {print $7}') GB available)" | note "$name"
    "$PY" "$@" --jobs "$jobs" > "$log" 2>&1 &
    local pid=$!
    while kill -0 "$pid" 2> /dev/null; do
        sleep "$POLL"
        n=$(grep -c "^  \[" "$log")
        if [ $((n / EVERY)) -gt $((last / EVERY)) ]; then
            echo "$name: $n solves done ($(grep -m1 "solves to run" "$log" | awk '{print $3}') to run)" | note "$name"
            last=$n
        fi
        if [ "$(oom_kills)" -gt "$oom0" ]; then
            stop_tree "$pid"
            { echo "$name: a solver process was killed for lack of memory after $n solves ($jobs at a time)."
              echo "Stopped; finished solves are kept. Restart with fewer at a time."
              $OOMCMD 2> /dev/null | grep "Killed process" | tail -1; } | note "$name FAILED"
            return 1
        fi
        if [ "$n" -eq "$prev" ]; then idle=$((idle + POLL)); else idle=0; warned=0; fi
        prev=$n
        if [ "$idle" -ge $((STALL * 60)) ] && [ "$warned" -eq 0 ] && [ "$idle" -gt 0 ]; then
            echo "$name: no new solve for $STALL minutes (at $n). Check the log: $log" | note "$name stalled?"
            warned=1
        fi
    done
    wait "$pid"
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        { echo "$name stopped (exit $rc). Last lines of $log:"; tail -5 "$log"; } | note "$name FAILED"
        return "$rc"
    fi
    { echo "$name finished."; sed -n '/^solved /,$p' "$log" | head -c 3500; } | note "$name done"
    return 0
}

NEARMISS_RHO=0,0.05 run "Near-miss study (light)" "$LOGS/Near_Miss_Study_Light.log" "${JOBS:-$(jobs_for "$GB_LIGHT")}" Crossings/Near_Miss_Study.py || exit 1
NEARMISS_RHO=0.1,1 run "Near-miss study (dense)" "$LOGS/Near_Miss_Study.log" "${JOBS:-$(jobs_for "$GB_NEAR")}" Crossings/Near_Miss_Study.py || exit 1
echo "Near-miss study done. Send Results/Sky130/Near_Miss_Study.jsonl." | note "Near-miss study done"