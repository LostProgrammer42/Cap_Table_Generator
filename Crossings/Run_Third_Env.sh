#!/bin/bash
# Run Crossings/Third_Layer_Env_Study.py (264 solves) with ntfy notifications.
#   start:  nohup bash ~/PEX_Tool/Cap_Table_Generator/Crossings/Run_Third_Env.sh > ~/third_env.log 2>&1 &
#   stop:   kill $(cat ~/third_env.pid)          (finished solves are kept; starting again goes on from there)
# Results: Results/Sky130/Third_Layer_Env_Study.jsonl.  Log: Results/Sky130/Logs/Third_Layer_Env_Study.log.
# Memory per case GB (default 12): measured 1.4 - 4.2 GB on five cases; the largest (neighbours 8x away) were not measured,
# the older third-layer study needed up to 11.6 GB.  The largest run first.  Jobs = available memory / GB, at most the cores (JOBS sets it).
# Notes: start, every EVERY (40) solves, no new solve for STALL (60) minutes, out of memory, stopped, done, script killed.
set -u
CTG="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/sampex_env/bin/python3}"; TOPIC="${TOPIC:-sampex-stavan-7391}"
GB="${GB:-12}"; EVERY="${EVERY:-40}"; STALL="${STALL:-60}"; POLL="${POLL:-30}"; OOMCMD="${OOMCMD:-sudo -n dmesg}"; ARGS="${ARGS:-}"
export SAMPEX_STACK="$CTG/Stacks/Stack_Sky130.cfg" SAMPEX_RESULTS="${SAMPEX_RESULTS:-$CTG/Results/Sky130}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
LOG="$SAMPEX_RESULTS/Logs/Third_Layer_Env_Study.log"; mkdir -p "$SAMPEX_RESULTS/Logs"; cd "$CTG" || exit 1
PIDFILE="$HOME/third_env.pid"
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2> /dev/null; then echo "already running (pid $(cat "$PIDFILE"))"; exit 1; fi
if pgrep -f "[T]hird_Layer_Env_Study.py --jobs" > /dev/null; then echo "a study is still running without its script; stop it first: pkill -f Third_Layer_Env_Study.py"; exit 1; fi
echo $$ > "$PIDFILE"; ENDED="/tmp/third_env_ended.$$"; rm -f "$ENDED"

note() { local i; for i in 1 2 3 4 5; do
    [ "$(printf '%s' "$2" | curl -s -m 20 -H "Title: $1" --data-binary @- -o /dev/null -w '%{http_code}' "https://ntfy.sh/$TOPIC")" = 200 ] && return 0; sleep $((i * 5)); done; }
# watcher under its own name (a pkill on this script's name does not stop it): reports only if the script vanished without its own last note
setsid bash -c 'exec -a third_env_watch bash -c "while kill -0 $0 2> /dev/null; do sleep $1; done; [ -f \"$2\" ] || curl -s -H \"Title: Third-layer env study: script was killed\" -d \"The run script disappeared. Finished solves are kept; start it again to go on.\" https://ntfy.sh/$3 > /dev/null" "$0" "$1" "$2" "$3"' "$$" "$POLL" "$ENDED" "$TOPIC" > /dev/null 2>&1 &
finish() { touch "$ENDED"; rm -f "$PIDFILE"; note "$1" "$2"; }
S=""
stopstudy() { [ -n "$S" ] && { pkill -TERM -P "$S"; kill "$S"; sleep 2; pkill -KILL -P "$S"; kill -9 "$S"; } 2> /dev/null; }
trap 'stopstudy; finish "Third-layer env study: stopped" "Stopped by hand. Finished solves are kept."; exit 1' TERM INT
ooms() { $OOMCMD 2> /dev/null | grep -c "Killed process"; }

FREE=$(free -g | awk '/^Mem:/ {print $7}'); J=$((FREE / GB)); [ "$J" -lt 1 ] && J=1; [ "$J" -gt "$(nproc --all)" ] && J=$(nproc --all); J="${JOBS:-$J}"
O0=$(ooms)
"$PY" Crossings/Third_Layer_Env_Study.py --jobs "$J" $ARGS > "$LOG" 2>&1 & S=$!
note "Third-layer env study: started" "$J at a time, $FREE GB available, $GB GB per case"
LAST=0; N0=-1; QUIET=$(date +%s); WARNED=0
while kill -0 "$S" 2> /dev/null; do
    sleep "$POLL" & wait $!
    N=$(grep -c '^  \[' "$LOG")
    if [ "$(ooms)" -gt "$O0" ]; then stopstudy; finish "Third-layer env study: FAILED" "Out of memory after $N solves with $J at a time. Start again with a larger GB, e.g. GB=$((GB * 2))."; exit 1; fi
    if [ "$N" != "$N0" ]; then N0=$N; QUIET=$(date +%s); WARNED=0; fi
    if [ $((N / EVERY)) -gt $((LAST / EVERY)) ]; then LAST=$N; note "Third-layer env study: $N solves" "$(grep '^  \[' "$LOG" | tail -1)"; fi
    if [ "$WARNED" = 0 ] && [ $(($(date +%s) - QUIET)) -ge $((STALL * 60)) ]; then WARNED=1; note "Third-layer env study: slow" "No new solve for $STALL minutes ($N done)."; fi
done
wait "$S"; RC=$?
if [ "$RC" = 0 ]; then finish "Third-layer env study: done" "Send Results/Sky130/Third_Layer_Env_Study.jsonl. $(grep '^solver time' "$LOG")"
else finish "Third-layer env study: FAILED" "Exit code $RC. $(tail -2 "$LOG")"; exit 1; fi
