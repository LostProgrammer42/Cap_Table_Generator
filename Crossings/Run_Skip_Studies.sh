#!/bin/bash
# Run the two skip-layer studies (Dec 31), with ntfy notifications:
#   1. Ground/Ground_Skip_Study.py   a lone wire's substrate part with metal one / two layers away (170 solves)
#   2. Crossings/Skip_Layer_Study.py coupling between wires two / three layers apart (564 solves)
#   nohup bash ~/PEX_Tool/Cap_Table_Generator/Crossings/Run_Skip_Studies.sh > ~/skip_studies.log 2>&1 &
# Results: Results/Sky130/Ground_Skip_Study.jsonl, Skip_Layer_Study.jsonl (restart-safe).  Logs: Results/Sky130/Logs/.
# GB_GROUND (13) / GB_SKIP (4): memory one case may need (skip-layer cases measured 1.8 GB; ground stripe cases not
# measured, taken as the third-layer stripes: up to 11.6 GB).
#
# How many cases run at once: from the memory available when each part starts, divided by the memory one case may
# need (GB_GROUND / GB_SKIP above), at most the number of cores.  JOBS sets it by hand.
# Guards (each sends a notification):
#   - a solver process killed for lack of memory: the part is stopped and the script ends ("FAILED")
#   - no new solve for STALL minutes (default 90): one warning, the run goes on
#   - the script itself ends for any reason, also if it is killed: "run script ended"
# Other settings by environment: PY, TOPIC, EVERY (progress note every EVERY solves, default 20).
set -u
CTG="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/sampex_env/bin/python3}"
TOPIC="${TOPIC:-sampex-stavan-7391}"
EVERY="${EVERY:-20}"
STALL="${STALL:-90}"
GB_GROUND="${GB_GROUND:-13}"; GB_SKIP="${GB_SKIP:-4}"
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
  { echo "Run_Skip_Studies.sh ended ($(date)). Last lines of $HOME/skip_studies.log:"; tail -3 "$HOME/skip_studies.log" 2> /dev/null; } | note "run script ended"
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

run "Ground skip study" "$LOGS/Ground_Skip_Study.log" "${JOBS:-$(jobs_for "$GB_GROUND")}" Ground/Ground_Skip_Study.py || exit 1
run "Skip-layer study" "$LOGS/Skip_Layer_Study.log" "${JOBS:-$(jobs_for "$GB_SKIP")}" Crossings/Skip_Layer_Study.py || exit 1
echo "Both skip-layer studies done. Send Results/Sky130/Ground_Skip_Study.jsonl and Skip_Layer_Study.jsonl." | note "Skip studies done"