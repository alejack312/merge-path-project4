#!/usr/bin/env bash
# Bisect: does warm-up length, or run order, explain the small-d gap between ./part2 and
# check_and_time (same back-to-back protocol, same session)? Run on a GPU host:
#     bash scripts/run_bisect.sh [OUT_DIR]      then: python3 scripts/analyze_bisect.py OUT_DIR
# Order: part2 (cool GPU), then q2a b2b sweeps at warm-up 0, 3000, 0, 3000 (ABAB, controls
# drift), 300 once, then part2 again (hot GPU). Clock, power and temperature are logged.
set -uo pipefail
export TZ=UTC
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/results/bisect}"
mkdir -p "$OUT" && OUT="$(cd "$OUT" && pwd)"  # absolute: the script cds into src/ below
LOG="$OUT/run.log"
: > "$LOG"
log() { echo "$@" | tee -a "$LOG"; }
cd "$ROOT/src" || exit 1
ARCH="${ARCH:-sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')}"
log "start $(date -u +%FT%TZ) arch $ARCH commit $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null)"
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.sm --format=csv | tee -a "$LOG"
if [ ! -x part2 ] || [ ! -x check_and_time ]; then
  make ARCH="$ARCH" part2 check_and_time 2>&1 | tail -3 | tee -a "$LOG"
fi
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active \
  --format=csv -lms 500 > "$OUT/clocks.csv" 2>/dev/null &
CLK=$!
trap 'kill $CLK 2>/dev/null' EXIT
: > "$OUT/phases.txt"
mark() { echo "$1,$(date +%s%3N)" >> "$OUT/phases.txt"; }

log "== part2 first"; mark part2_first_start
./part2 > "$OUT/part2_first.log" 2>&1
mark part2_first_end
for r in 1 2; do
  for w in 0 3000; do
    log "== q2a b2b warmup $w round $r"; mark "w${w}_r${r}_start"
    ./check_and_time --sweep q2a --method b2b --warmup-ms "$w" --csv "$OUT/q2a_w${w}_r${r}.csv" 2>&1 | tail -1 | tee -a "$LOG"
    mark "w${w}_r${r}_end"
  done
done
log "== q2a b2b warmup 300"; mark w300_r1_start
./check_and_time --sweep q2a --method b2b --warmup-ms 300 --csv "$OUT/q2a_w300_r1.csv" 2>&1 | tail -1 | tee -a "$LOG"
mark w300_r1_end
log "== part2 last"; mark part2_last_start
./part2 > "$OUT/part2_last.log" 2>&1
mark part2_last_end
kill $CLK 2>/dev/null
log "done $(date -u +%FT%TZ)"
