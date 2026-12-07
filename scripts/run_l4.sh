#!/usr/bin/env bash
# Builds, checks and times every kernel on an NVIDIA L4, then plots the results.
#
# Run from the repository root on a machine with an L4 (for example a Colab
# runtime with the L4 GPU selected):
#     bash scripts/run_l4.sh
#
# Steps, in order. The script stops at the first failure.
#   1. Record the GPU, driver and nvcc version.
#   2. Build all four programs for sm_89 (the L4's compute capability).
#   3. make verify    every kernel against std::merge / std::sort (about 1000 cases).
#   4. make sanitize  the same checks at small sizes under memcheck, racecheck and synccheck.
#   5. ./part3        Koshik's Part 3 program, including the memory-placement study.
#   6. Sweeps         q1, q2a, q2b, q3 (q3 includes thrust::merge), forward then reverse.
#   7. Plots          results/figures/l4/ via scripts/plot_unified.py --gpu l4.
#
# Outputs: results/l4/sweep_*_l4.csv, results/l4/run_l4.log, results/figures/l4/*.png.
# It takes roughly 30 to 45 minutes, most of it in the sanitizers and the q3 sweep.
# Commit the results/l4/ and results/figures/l4/ folders when it finishes.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/results/l4"
mkdir -p "$OUT"
LOG="$OUT/run_l4.log"
: > "$LOG"
log() { echo "$@" | tee -a "$LOG"; }

log "== GPU"
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv | tee -a "$LOG"
nvcc --version | tail -2 | tee -a "$LOG"
if ! nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "L4"; then
    log "This GPU is not an L4. Change the runtime type to L4 and run again."
    exit 1
fi
COMMIT="$(git -C "$ROOT" rev-parse --short HEAD)"
BRANCH="$(git -C "$ROOT" rev-parse --abbrev-ref HEAD)"
log "commit $COMMIT on $BRANCH"

cd "$ROOT/src"
log "== build"
make ARCH=sm_89 all 2>&1 | tee -a "$LOG"

log "== verify"
./check_and_time --verify 2>&1 | tail -4 | tee -a "$LOG"

log "== sanitize"
make ARCH=sm_89 sanitize 2>&1 | grep -E "ERROR SUMMARY|RACECHECK SUMMARY|PASS|FAIL" | tee -a "$LOG"

log "== part3"
./part3 > "$OUT/part3_l4.log" 2>&1
grep -E "FAIL|PASS|Status" "$OUT/part3_l4.log" | tail -12 | tee -a "$LOG"

log "== sweeps"
for q in q1 q2a q2b q3; do
    name="sweep_${q}_l4.csv"
    [ "$q" = "q3" ] && name="sweep_q3_thrust_l4.csv"
    csv="$OUT/$name"
    rm -f "$csv"   # check_and_time writes the GPU and column headers into a new file
    ./check_and_time --sweep "$q" --csv "$csv" | tee -a "$LOG"
    ./check_and_time --sweep "$q" --reverse --csv "$csv" | tee -a "$LOG"
    echo "# source: branch $BRANCH commit $COMMIT, scripts/run_l4.sh, $(date -u +%Y-%m-%d); forward pass first, then reverse" >> "$csv"
done

log "== plots"
cd "$ROOT"
python3 scripts/plot_unified.py --gpu l4 | tee -a "$LOG"

log "== done: commit results/l4/ and results/figures/l4/"
