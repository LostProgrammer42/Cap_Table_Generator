#!/bin/bash
# Run the two crossing research studies on the Sky130 ITF stack (Dec 30), with ntfy notifications.
#   nohup bash ~/PEX_Tool/Cap_Table_Generator/Crossings/Run_Crossing_Studies.sh > ~/crossing_studies.log 2>&1 &
# Runs, in order:
#   1. Third_Layer_Study.py, all pairs                 (--jobs JOBS)
#   2. Long_Arm_Study.py, wires up to 24 um             (--jobs JOBS)
#   3. Long_Arm_Study.py, the 32 um wires               (--jobs LONG_JOBS: these need the most memory)
# Results: Results/Sky130/Third_Layer_Study.jsonl and Long_Arm_Study.jsonl (restart-safe: rerun the same command).
# Logs: Results/Sky130/Logs/.  Settings by environment: PY, TOPIC, JOBS (default 8), LONG_JOBS (default 3), EVERY (20).
set -u
CTG="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/sampex_env/bin/python3}"
TOPIC="${TOPIC:-sampex-stavan-7391}"
JOBS="${JOBS:-8}"
LONG_JOBS="${LONG_JOBS:-3}"
EVERY="${EVERY:-20}"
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

run() {    # run NAME LOG script args...
    local name="$1" log="$2"; shift 2
    "$PY" "$@" > "$log" 2>&1 &
    local pid=$! last=0 n
    while kill -0 "$pid" 2> /dev/null; do
        n=$(grep -c "^  \[" "$log")
        if [ $((n / EVERY)) -gt $((last / EVERY)) ]; then
            echo "$name: $n solves done ($(grep -m1 "solves to run" "$log" | awk '{print $3}') to run)" | note "$name"
            last=$n
        fi
        sleep 60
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

echo "Crossing studies starting: third-layer, then long arms (JOBS $JOBS, 32 um with $LONG_JOBS)" | note "Crossing studies"

run "Third-layer study" "$LOGS/Third_Layer_Study.log" Crossings/Third_Layer_Study.py --jobs "$JOBS" || exit 1
run "Long-arm study (8-24 um)" "$LOGS/Long_Arm_Study_24.log" Crossings/Long_Arm_Study.py --lengths 8,16,24 --jobs "$JOBS" || exit 1
run "Long-arm study (32 um)" "$LOGS/Long_Arm_Study_32.log" Crossings/Long_Arm_Study.py --lengths 8,16,24,32 --jobs "$LONG_JOBS" || exit 1
echo "All crossing studies done. Send Results/Sky130/Third_Layer_Study.jsonl, Long_Arm_Study.jsonl and the Logs." | note "Crossing studies done"