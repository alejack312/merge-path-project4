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
