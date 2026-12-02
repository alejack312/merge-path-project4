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

### Hypothesis (unverified at time of writing)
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
