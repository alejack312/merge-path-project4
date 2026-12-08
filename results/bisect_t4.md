# Bisect on a Colab T4: warm-up length vs the standalone/unified gap (2026-12-08)

Follows [protocol_ab_t4.md](protocol_ab_t4.md), which showed that the timing protocol (single launch vs
back-to-back) costs only 2 to 4 us per launch and does not explain the 1.4x to 1.5x gap between the
standalone `./part2` and `check_and_time` at d = 16 to 100. This run changes one thing at a time.

**GPU: Tesla T4 (sm_75), driver 580.82.07, CUDA 13.0.** Not the L4.
Code: `unified-koshik` at `7e7cfa6` plus the `--method` patch (uncommitted at run time).
Run: `bash scripts/run_bisect.sh` then `python3 scripts/analyze_bisect.py`, about 6 minutes.
Q2a merge, N = 50,000, int. Every column except `part2_*` is `check_and_time --method b2b`
(mean of 200 back-to-back launches, the standalone protocol), changing **only `--warmup-ms`**.
Order: `part2_first` (cool GPU, 40 C), then warm-up 0, 3000, 0, 3000 (ABAB), then 300, then `part2_last`.

## Q2a merge, ms per launch

| d | part2_first | w0 r1 | w0 r2 | w300 | w3000 r1 | w3000 r2 | part2_last |
|---|---|---|---|---|---|---|---|
| 16 | 0.0336 | 0.0335 | 0.0333 | 0.0491 | 0.0447 | 0.0482 | 0.0337 |
| 32 | 0.0663 | 0.0658 | 0.0658 | 0.1006 | 0.0939 | 0.1030 | 0.0669 |
| 64 | 0.1336 | 0.1379 | 0.1405 | 0.2058 | 0.1942 | 0.2098 | 0.1331 |
| 100 | 0.2357 | 0.2400 | 0.2551 | 0.3553 | 0.3288 | 0.3743 | 0.2882 |
| 128 | 0.3084 | 0.3131 | 0.3362 | 0.4213 | 0.3886 | 0.4310 | 0.3617 |
| 256 | 0.7209 | 0.7338 | 1.0014 | 0.8809 | 0.8322 | 0.9248 | 0.8891 |
| 512 | 2.0299 | 1.5862 | 2.1252 | 1.8404 | 1.7650 | 1.9949 | 2.0041 |
| 768 | 3.1638 | 3.4421 | 3.5188 | 3.2228 | 3.1068 | 3.3470 | 3.6380 |
| 1024 | 3.8008 | 4.1033 | 4.3606 | 4.0312 | 3.9383 | 4.0623 | 4.1624 |

Ratio to `part2_first`:

| d | w0 r1 | w0 r2 | w300 | w3000 r1 | w3000 r2 | part2_last |
|---|---|---|---|---|---|---|
| 16 | 1.00 | 0.99 | 1.46 | 1.33 | 1.43 | 1.00 |
| 32 | 0.99 | 0.99 | 1.52 | 1.42 | 1.55 | 1.01 |
| 64 | 1.03 | 1.05 | 1.54 | 1.45 | 1.57 | 1.00 |
| 100 | 1.02 | 1.08 | 1.51 | 1.40 | 1.59 | 1.22 |
| 128 | 1.02 | 1.09 | 1.37 | 1.26 | 1.40 | 1.17 |
| 256 | 1.02 | 1.39 | 1.22 | 1.15 | 1.28 | 1.23 |
| 512 | 0.78 | 1.05 | 0.91 | 0.87 | 0.98 | 0.99 |
| 768 | 1.09 | 1.11 | 1.02 | 0.98 | 1.06 | 1.15 |
| 1024 | 1.08 | 1.15 | 1.06 | 1.04 | 1.07 | 1.10 |

## GPU state per phase (500 ms samples of `nvidia-smi`)

| phase | seconds | SM clock median (min to max) MHz | power median W | max temp C |
|---|---|---|---|---|
| part2_first | 86 | 1507 (300 to 1590) | 37.6 | 61 |
| w0 r1 | 17 | 1590 (585 to 1590) | 39.7 | 62 |
| w3000 r1 | 59 | 1065 (585 to 1590) | 66.5 | 74 |
| w0 r2 | 17 | 1470 (585 to 1590) | 45.1 | 74 |
| w3000 r2 | 59 | 1013 (585 to 1590) | 65.5 | 80 |
| w300 | 21 | 1335 (585 to 1590) | 46.7 | 76 |
| part2_last | 90 | 1208 (585 to 1590) | 48.4 | 80 |

## What this shows

- **Intervention on warm-up length:** with no warm-up, the unified harness reproduces the standalone
  `part2` at d = 16 to 128 (ratio 0.99 to 1.09 in both rounds). With a 3000 ms warm-up it reads
  1.26x to 1.59x slower at d = 16 to 128. 300 ms gives 1.37x to 1.54x. Same code, same protocol.
- **The logged clocks move with it:** the SM clock median is about 1590 and 1470 MHz in the no-warm-up
  phases and about 1065 and 1013 MHz in the 3000 ms phases, at about 66 W (the T4 limit is 70 W). The ratio
  1590 / 1065 = 1.49 is the size of the small-d slowdown. That is consistent with a power-capped clock
  under sustained load. We did not lock the clocks, so the mechanism is not isolated.
- **Large d:** the warm-up matters little at d >= 512 (ratios 0.78 to 1.15). `part2` itself runs for
  hundreds of milliseconds there. Noise at large d is about +/- 10% to 15% (the d = 256 and d = 512
  outliers).
- **Run order:** `part2_last`, on a hot GPU (80 C, clock median 1208), matches `part2_first` at
  d <= 64 (1.00 to 1.01) and is 1.10x to 1.23x slower from d = 100 up.

## Not shown

- This is a T4. The L4 has a different power limit and clock behaviour. The same mechanism is a hypothesis
  for the L4 gap, not a result.
- Not tested: clock locking, input generation, buffers allocated.
- Warm-up 0 still includes the single verification launch and whatever the GPU was doing before.
- The standalone and unified numbers are both valid readings of different GPU states. The 3 s warm-up
  reads a sustained, power-capped state. The short burst reads boost clocks.
