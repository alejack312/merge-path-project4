# Timing notes

## 2026-12-02: the "d = 1024 is slow" outlier was a GPU-state artifact

**Host:** Colab, Tesla T4 (sm_75), driver 580.82.07, nvcc 13.0.

### What we saw
The first Q2a sweep (`q2a_sweep_t4.csv`, N = 10000, median of 20 launches) showed
d = 1024 at 2.04 ms, versus 0.85 ms for d = 1000. That is 2.4x the time for 2.4% more work.

### Re-run: d = 1000, 1016, 1020, 1023 and 1024, then 1000, 1020, 1023 and 1024 again, three times (ms)

| run | 1000 | 1016 | 1020 | 1023 | 1024 | second pass (1000/1020/1023/1024) |
|-----|------|------|------|------|------|-----------------------------------|
| 1   | 2.11 | 1.98 | 2.12 | 2.11 | 2.13 | 2.11 / 2.12 / 2.11 / 2.13 |
| 2   | 1.18 | 1.18 | 2.12 | 2.12 | 2.13 | 2.12 / 2.12 / 2.11 / 2.13 |
| 3   | 1.35 | 1.36 | 1.35 | 2.11 | 2.13 | 2.11 / 2.12 / 2.11 / 2.13 |

### Reading
- Every d between 1000 and 1024 lands on one of two levels: about 1.2–1.35 ms or about 2.11 ms.
  The level depends on **when** a d is measured, not on d itself.
- Each run starts on the fast level and then drops to about 2.11 ms and stays there.
- In the first sweep, d = 1024 was the last row, measured after the drop. The rows for
  d <= 768 were probably measured on the fast level, so the first curve mixes both levels and
  is **not comparable row to row**.

### Hypothesis (unverified at time of writing; see the warm re-run below, which does not confirm it)
The T4 (70 W, passively cooled) lowers its SM clock under sustained load because of power
or temperature limits. The 1-launch warm-up in `time_kernel_ms` cannot reach that steady state.

### Fix applied to the method
- `./q2a --sweep` now runs the kernel back to back for `--warmup-ms` (default 3000 ms)
  before timing each d, so every row is measured at the sustained clock.
- Each row carries `unix_ms`, so it can be matched to an `nvidia-smi` log of
  `clocks.sm, temperature.gpu, power.draw` recorded during the sweep.
- `--reverse` runs d from large to small. If the curve is the same in both orders, order
  (and so GPU state) no longer shapes the result.

`q2a_sweep_t4.csv` is kept as the record of the first, uncontrolled run. Do not plot it.
Use `q2a_sweep_t4_warm.csv`, once it exists.

### Warm re-run (commit 0d4dcfe, same T4 session): result

`q2a_sweep_t4_warm.csv` holds a forward pass and a `--reverse` pass, each with a 3000 ms
warm-up per d. `nvidia-smi` logged the clocks every 500 ms during both passes (176 samples).

| d | forward ms | reverse ms | diff |
|------|-------|-------|------|
| 2    | 0.0055 | 0.0071 | small-d values are a few microseconds, so noise dominates |
| 32   | 0.0243 | 0.0266 | 9% |
| 128  | 0.1145 | 0.1183 | 3% |
| 512  | 0.4983 | 0.5093 | 2% |
| 513  | 0.6221 | 0.6241 | 0.3% |
| 1000 | 1.0421 | 1.0667 | 2% |
| 1024 | 1.0557 | 1.0650 | 1% |

- **The d = 1024 outlier is gone.** d = 1024 now takes the same time as d = 1000 (about 1.06 ms)
  in both orders.
- **Forward and reverse agree** within about 1–3% for d >= 128, so the order of measurement
  no longer shapes the curve.
- **The clock log shows power-cap throttling, but that does not explain the slow level.**
  At idle the GPU sat at 1590 MHz (its maximum). Under sustained load it dropped to
  1260–1365 MHz at about 68–70 W, with throttle reason `0x4` (SW power cap in NVML's
  clock-event-reason bitmask; recalled from NVML docs and not re-checked; the T4's limit is
  70 W). But these warm, power-capped runs are the **fast** ones (about 1.06 ms at
  d = 1000–1024), even faster than the "fast" level in the earlier re-run (1.18–1.35 ms). The
  earlier slow level (about 2.11 ms) is about 2x slower than that, and an SM clock drop from
  about 1590 to about 1300 MHz cannot cause a 2x slowdown. **So the hypothesis above is not
  confirmed.** Whatever caused the 2.11 ms state did not happen in this run, and its cause
  is still unknown. Candidates (none tested): memory-clock changes that the SM clock doesn't
  show, another tenant on the shared Colab host, or leftover state from the sanitizer runs
  just before.
- **What the fix does guarantee:** with the warm-up, both passes measured every d in one
  state, the result does not depend on order, and the d = 1024 outlier is gone. If a later
  session shows the 2.11 ms level again, the matching `unix_ms` rows plus a clock log that
  also records `clocks.mem` are the way to find it.
- **Remaining noise:** the clock still moves within about 1260–1365 MHz under the cap. Read
  differences below about 3% as noise.
- **Use this file for plots.** Report the forward pass, with the reverse pass as the
  error bar, or plot their mean.

Observed shape (warm data, for the slides; the explanations below are not verified):
- ns per element is high for d <= 8, falls to its lowest at d = 16–32, then stays flat at
  about 0.09–0.10 ns/element up to d = 1024. This looks like a memory-bound kernel once
  there's enough work per launch.
- d = 513 is about 20% worse per element than d = 512. Only one 513-thread pair fits per
  block, so a block is about half full; this is the `(1024/d)*d` thread-count rule at work.

## 2026-12-07: Q3 merge-stage sweep (mergeLarge_k only)

- **Host:** Tesla T4 (sm_75), driver 580.82.07, CUDA 13.0, Google Colab. Commit `695c996`, build `nvcc -O3 -std=c++17 -lineinfo -arch=sm_75 -Icommon`, seed 12345.
- **Method:** the same as the warm Q2a re-run. For each d we ran 3000 ms of back-to-back launches, then took the median of 20 launches, timing the kernel only. The forward pass ran from d = 2^16 to 2^28, and the reverse pass ran straight after it in the same session. Both passes are in `results/q3_sweep_t4_warm.csv`. `aSplit[]` came from the host search, so only `mergeLarge_k` is timed.
- **Clock log:** `nvidia-smi` logged `clocks.sm`, `clocks.mem`, temperature and power every 500 ms into `/content/q3_clocks.csv` on the Colab host (424 samples). That file was not copied into the repository. Its summary: the memory clock stayed at 5000 MHz in every sample taken under load. The SM clock moved between 585 MHz (193 samples, most likely the idle gaps while the host generated and sorted inputs, not checked against `unix_ms`) and 1590 MHz, with most loaded samples at 1320–1350 MHz or at 1590 MHz. We did not line the clock samples up with each row's `unix_ms`.
- **Noise:** the forward and reverse medians agree within 0.5% for every d from 2^24 to 2^28, where each launch lasts 1.4 to 21.6 ms. Between 2^19 and 2^23 they agree within 6%, the largest gap being 5.9% at 2^19 (0.0406 ms forward, 0.0430 ms reverse). Read differences below about 6% as noise for d under 2^24, and below about 1% above it.
- **Incident:** the cell that ran the sweep ended with `pkill -f lms` to stop the clock logger, and that pattern also matched the cell's own shell, which killed the cell after the reverse pass had finished. All rows had already been written to the CSV, so no data was lost. Stop the logger with `pkill nvidia-smi` next time.
- **Not measured yet:** `partition_k`, `naiveMerge_k` and the total pipeline time. Rerun the sweep once 04-02 is integrated, with the clock log saved to `results/q3_clocks.csv`.

## 2026-12-07: unified codebase (Koshik's kernels) under our timing method

Host: Colab, Tesla T4 (sm_75), CUDA 13.0, branch `unified-koshik`. Files: `results/unified/sweep_q{1,2a,2b,3}_t4.csv`, produced by `check_and_time --sweep` (3000 ms warm-up, median of 20 launches, forward then reverse). Every row has correct=1. Before the sweep, `make verify` passed 1011 of 1011 cases (largest d = 2^29), and `make sanitize` reported 0 errors and 0 hazards under memcheck, racecheck and synccheck.

What we read from it:
- Q3 settles at 0.042 to 0.044 ns per element (about 180 to 190 GB/s counting read and write) from 8M upward in the forward pass. Koshik's own run showed a dip to about 110 GB/s between 10M and 40M. Under our warm-up the dip is gone, so we attribute it to his timing method, not to the kernel.
- The reverse Q3 pass is up to 18% slower between 8M and 67M (0.052 against 0.044 ns per element at 16M). The two passes agree within 4% at 2^28 and 2^29. We have not explained this order effect.
- Q2a runs at 0.05 to 0.08 ns per element up to d = 1024. d = 513 is the slowest point (0.098 to 0.101), because each pair gets a 513-thread block, whose 17th warp holds a single thread (our unprofiled reading).
- Q2b grows from 0.08 ns per element at d = 2 to about 0.32 at d = 1024, as expected from log2(d) merge passes.
- Q1 is a single block, so its time (4.5 to 6.4 microseconds) is launch latency, flat in d.

## 2026-12-07: Q3 against a thrust::merge baseline, after the Codex review fixes

Branch `unified-koshik` at 724dbd4, same Colab T4 (sm_75, CUDA 13.0), same method (3000 ms warm-up, median of 20 launches, forward then reverse). Data: `results/unified/sweep_q3_thrust_t4.csv`. The Q3 sweep now times `thrust::merge` on the same inputs right before Koshik's kernel at each d, and checks both outputs against `std::merge`. Every row is correct.

Checks run first on this commit: `make verify` passed 1013 of 1013 cases (the two new Q2a grid cases included), `make sanitize` passed 514 of 514 quick cases under memcheck, racecheck and synccheck with no errors, and `./part3` exited 0 with all six memory-placement variants now checked against the CPU reference.

| d | Thrust (ns/elem) | Koshik (ns/elem) | Koshik vs Thrust |
|---|---|---|---|
| 2^16 | 0.322 | 0.188 | 1.7x faster |
| 2^18 | 0.464 | 0.074 | 6.3x faster |
| 2^20 | 0.152 | 0.061 | 2.5x faster |
| 2^22 | 0.065 | 0.048 | 1.4x faster |
| 2^24 | 0.048 | 0.042 | 1.13x faster |
| 2^25 | 0.042 | 0.041 | level |
| 2^26 | 0.040 | 0.042 | Thrust 5% faster (2% in the reverse pass) |
| 2^28 | 0.039 | 0.039 | Thrust up to 2% faster forward, level in reverse |
| 2^29 | 0.038 | 0.038 | level |

(Forward pass shown. The reverse pass agrees within 3% except for Thrust at 2^19 and 2^21.)

- Koshik's kernel clearly beats Thrust below about 32M elements, where Thrust's fixed costs dominate. From 2^25 up both reach about 0.038 to 0.041 ns per element (about 195 to 210 GB/s counting read and write, against the T4's 320 GB/s peak), and the difference stays within 5%. At large d, both are bound by memory bandwidth.
- In this run the forward and reverse passes of Koshik's kernel agree within about 3% at every size. The up-to-18% reverse slowdown recorded in the previous entry did not reappear. The only change in the procedure is the Thrust run just before each Q3 measurement, so the earlier gap looks like a run-to-run effect, not a property of the kernel. We have not tested this further.
- Koshik's kernel is also slightly faster here than in the previous sweep at large d (0.039 against 0.042 ns per element at 2^28). The kernel did not change, so we treat about 5% as the run-to-run spread on this Colab T4.
