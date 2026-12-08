# Same-session timing-protocol A/B on a Colab T4 (2026-12-08)

Purpose: the Dec 6 standalone `part2` harness and the unified `check_and_time` sweeps timed the
same kernels differently and disagreed (L4: 1.05x to 1.6x). This run times both protocols in one
session on one GPU. It was run on a **Tesla T4 (sm_75, driver 580.82.07, CUDA 13.0.88)**, not the L4.

Code: branch `unified-koshik` at `7e7cfa6` plus the `--method single|b2b|both` patch to
`src/check_and_time.cu` and `scripts/run_protocol_ab.sh` (uncommitted when the run was made).
Run: `bash scripts/run_protocol_ab.sh`, 3000 ms warm-up per d, forward and reverse passes,
all rows verified against `std::merge` / `std::sort`. About 12 minutes. N = 50,000, int.

- **single**: median of 20 launches, each timed alone (the unified protocol).
- **b2b**: mean of 200 back-to-back launches in one event interval (1000 for Q1), same d, same buffers,
  same session, order alternating by d (the standalone protocol).
- **part2**: the standalone `./part2` binary run last in the same session (`fixed_N_50k`, int).

Raw per-phase clock statistics were not obtained (the notebook session reconnected before the last
cell could run). The raw CSVs were left on the Colab VM and are not saved here.

## Q1 (one block), ms

| d | single | b2b | single / b2b |
|---|---|---|---|
| 2 | 0.0044 | 0.0035 | 1.27 |
| 16 | 0.0055 | 0.0034 | 1.64 |
| 128 | 0.0053 | 0.0035 | 1.53 |
| 512 | 0.0061 | 0.0036 | 1.69 |
| 1024 | 0.0058 | 0.0027 | 2.14 |

## Q2a, ms (single / b2b are the unified harness, part2 is the standalone harness)

| d | single | b2b | part2 | single/b2b | single/part2 | b2b/part2 |
|---|---|---|---|---|---|---|
| 2 | 0.0076 | 0.0048 | | 1.58 | | |
| 8 | 0.0204 | 0.0168 | | 1.21 | | |
| 16 | 0.0523 | 0.0483 | 0.0348 | 1.08 | 1.50 | 1.39 |
| 32 | 0.1052 | 0.1025 | 0.0693 | 1.03 | 1.52 | 1.48 |
| 64 | 0.2129 | 0.2083 | 0.1450 | 1.02 | 1.47 | 1.44 |
| 100 | 0.3729 | 0.3717 | 0.2540 | 1.00 | 1.47 | 1.46 |
| 128 | 0.4439 | 0.4341 | 0.3675 | 1.02 | 1.21 | 1.18 |
| 256 | 0.9435 | 0.9533 | 0.8971 | 0.99 | 1.05 | 1.06 |
| 512 | 1.9770 | 2.0085 | 2.1164 | 0.98 | 0.93 | 0.95 |
| 768 | 3.2245 | 3.3172 | 3.5306 | 0.97 | 0.91 | 0.94 |
| 1024 | 4.0080 | 4.0165 | 4.3095 | 1.00 | 0.93 | 0.93 |

## Q2b, ms

| d | single | b2b | part2 | single/b2b | single/part2 | b2b/part2 |
|---|---|---|---|---|---|---|
| 16 | 0.1034 | 0.1002 | 0.0754 | 1.03 | 1.37 | 1.33 |
| 32 | 0.2424 | 0.2407 | 0.2123 | 1.01 | 1.14 | 1.13 |
| 64 | 0.5808 | 0.5767 | 0.6114 | 1.01 | 0.95 | 0.94 |
| 100 | 1.0953 | 1.1018 | 1.2295 | 0.99 | 0.89 | 0.90 |
| 128 | 1.3517 | 1.3466 | 1.4312 | 1.00 | 0.94 | 0.94 |
| 256 | 3.1161 | 3.1063 | 3.2135 | 1.00 | 0.97 | 0.97 |
| 512 | 7.1568 | 7.1138 | 7.3161 | 1.01 | 0.98 | 0.97 |
| 768 | 13.0835 | 13.1200 | 13.3492 | 1.00 | 0.98 | 0.98 |
| 1024 | 16.8550 | 16.9027 | 16.7937 | 1.00 | 1.00 | 1.01 |

## Registers per kernel (cuobjdump --dump-resource-usage)

`mergeSmallBatch_k<int>`: 20 in both the standalone `part2` binary and `check_and_time`.
`sortSmallBatch_k<int>`: 24 in both. Stack 0 and local 0 in all. SASS was not compared.

## GPU state over the whole run (500 ms samples, not split by phase)

SM clock min 360, median 1200, max 1590 MHz; memory clock 5000 MHz; power median 64.9 W, max 96.4 W;
temperature up to 82 C.

## What this does and does not show

- Same session, same buffers: the single-launch protocol reads about 2 to 4 us more per launch than
  back-to-back (Q1 at d = 1024: 5.8 vs 2.7 us; Q2a at d = 2 to 16 the absolute gap is 2.8 to 4.0 us).
  For Q2a and Q2b at d >= 64 the two protocols agree within about 3%.
- So on this T4 the protocol does **not** produce the 1.4x to 1.5x gap between the standalone and
  unified harnesses at d = 16 to 100: even with the same back-to-back protocol the unified harness
  is 1.39x to 1.48x slower than the standalone `part2` there (Q2a), and 1.33x at d = 16 (Q2b).
- At d >= 512 the order flips: the unified harness is 5% to 7% faster than the standalone one (Q2a).
- Not tested: input generation, the set of buffers allocated, host work between measurements,
  run order within the session (`part2` ran last, on a hot GPU), and the L4 itself.
- This was a T4. It does not show what caused the L4 gap, only that a timing-protocol difference
  is not enough to produce a gap of this size on the T4.
