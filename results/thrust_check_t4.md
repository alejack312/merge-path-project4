# Standalone Thrust output check (T4, 2026-12-08)

Question (Codex audit B3): does `thrust::merge` in the standalone `part3` harness produce the
same output as the CPU `std::merge`? The harness timed it but never compared it.

## What was run
- GPU: Tesla T4 (sm_75), CUDA 13.0, Colab VM freshly allocated for this run.
- Source: branch `unified-koshik` at 7e7cfa6, `src/part3_merge_big.cu` plus a 5-line patch
  (current local file, SHA-256 `912d3ca8…db00d4db70`, identical on the VM after patching).
- Patch: after the Thrust timing loop, copy `dM_thrust` to the host and compare with `hRef`
  (`hOut == hRef`); the row's `PASS` now also requires this. A mismatch prints
  `thrust::merge output differs from the CPU reference at d=…` to stderr.
- Command: `make ARCH=sm_75 part3 && ./part3`.

## Result
- Part 3 status: ALL TESTS PASSED. stderr was empty (0 bytes).
- 22 scaling rows (11 sizes, 200 000 to 100 000 000, for each of `int` and `float`): all `PASS`,
  so Thrust matched `std::merge` bit for bit in every one. 28 rows ending in `PASS` in the whole
  log, 0 ending in `FAIL`.

## What this shows
- On a T4, with the 11 sizes and 2 types above, `thrust::merge` is correct, so the standalone
  Thrust timings are timings of a correct result.

## What this does not show
- **It does not cover the L4 numbers.** The L4 `part3` run was taken before this check existed.
  The slide 6 chart label ("Thrust output unchecked in this harness") stays accurate for those
  numbers. The deck's checked Thrust comparison is still the unified sweep
  (`results/l4/sweep_q3_thrust_l4.csv`).
- Correctness was checked on one input per size from the harness's own generator, not on the
  edge cases the unified harness covers.
- The T4 timing ratios in this run (Thrust time divided by ours, 0.70 to 1.28) are not for the
  deck: different GPU, different protocol.
