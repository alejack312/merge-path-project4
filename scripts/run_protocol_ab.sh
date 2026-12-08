#!/usr/bin/env bash
# Same-session A/B of the two timing protocols on one GPU. Run from anywhere on a GPU host:
#     bash scripts/run_protocol_ab.sh [OUT_DIR]          (default OUT_DIR: results/protocol_ab)
# Env: ARCH (default: read from nvidia-smi), WARMUP_MS (default 3000), WITH_PART2 (default 1).
#
# What it records, all in one session:
#   - GPU, driver, nvcc, commit
#   - registers and shared memory per kernel for the standalone part2 binary and for
#     check_and_time (tests whether the build context changes the generated code)
#   - SM clock, memory clock, power, temperature and throttle reasons every 500 ms
#   - q1, q2a, q2b with --method both, forward and reverse: single-launch median and
#     back-to-back mean on the same d, buffers and session
#   - the standalone ./part2 output from the same session (the Dec 6 protocol)
# Then run: python scripts/analyze_protocol_ab.py OUT_DIR
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/results/protocol_ab}"
WARMUP_MS="${WARMUP_MS:-3000}"
WITH_PART2="${WITH_PART2:-1}"
mkdir -p "$OUT"
LOG="$OUT/run.log"
: > "$LOG"
log() { echo "$@" | tee -a "$LOG"; }

cd "$ROOT/src" || exit 1
ARCH="${ARCH:-sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')}"

log "== environment"
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv | tee -a "$LOG"
nvcc --version | tail -2 | tee -a "$LOG"
log "arch $ARCH, warmup ${WARMUP_MS} ms, commit $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
log "start $(date -u +%Y-%m-%dT%H:%M:%SZ)"

log "== build"
rm -f part2 check_and_time
make ARCH="$ARCH" part2 check_and_time 2>&1 | tee -a "$LOG"
if [ ! -x check_and_time ] || [ ! -x part2 ]; then log "BUILD FAILED"; exit 1; fi

log "== resource usage (registers, shared memory) of the batch kernels"
{
  for b in part2 check_and_time; do
    echo "--- $b"
    cuobjdump --dump-resource-usage "$b" 2>&1 | grep -A1 -E "Function .*(mergeSmallBatch|sortSmallBatch|mergeSmall_k)" | grep -v '^--$'
  done
} > "$OUT/resource_usage.txt"
cat "$OUT/resource_usage.txt" | tee -a "$LOG"

log "== quick correctness check"
./check_and_time --verify --quick 2>&1 | tail -3 | tee -a "$LOG"

log "== clock log"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active \
  --format=csv -lms 500 > "$OUT/clocks.csv" 2>/dev/null &
CLK=$!
trap 'kill $CLK 2>/dev/null' EXIT

: > "$OUT/phases.txt"
mark() { echo "$1,$(date +%s%3N)" >> "$OUT/phases.txt"; }

for q in q1 q2a q2b; do
  rm -f "$OUT/ab_$q.csv"
  log "== sweep $q forward"
  mark "${q}_forward_start"
  ./check_and_time --sweep "$q" --method both --warmup-ms "$WARMUP_MS" --csv "$OUT/ab_$q.csv" 2>&1 | tail -1 | tee -a "$LOG"
  log "== sweep $q reverse"
  mark "${q}_reverse_start"
  ./check_and_time --sweep "$q" --method both --reverse --warmup-ms "$WARMUP_MS" --csv "$OUT/ab_$q.csv" 2>&1 | tail -1 | tee -a "$LOG"
  mark "${q}_end"
done

if [ "$WITH_PART2" = "1" ]; then
  log "== standalone part2 (Dec 6 protocol), same session"
  mark "part2_start"
  ./part2 > "$OUT/part2_standalone.log" 2>&1
  mark "part2_end"
  grep -E "Status|FAIL" "$OUT/part2_standalone.log" | tee -a "$LOG"
fi

kill $CLK 2>/dev/null
log "done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
log "next: python $ROOT/scripts/analyze_protocol_ab.py $OUT"
