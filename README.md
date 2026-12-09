# Merge Big and Batch Sort Small (HPCA Project 4)

CUDA implementations of GPU Merge Path (Green, McColl & Bader, ICS 2012).
Team: Koshik Seeburrun, Alejandro Jackson. Sorbonne Universite, UM5IN952.

## Team and contributions

- **Koshik Seeburrun**: the kernels and experiments in `src/common.cuh` and `src/part1_merge_small.cu`, `src/part2_batch_merge_sort.cu` and `src/part3_merge_big.cu`, the figures, and `docs/README.md`.
- **Alejandro Jackson**: the verification and timing harness (`src/check_and_time.cu`, `make verify` / `sanitize` / `sweep`), the L4 run script (`scripts/run_l4.sh`), the T4 comparison against the earlier kernels (`results/COMPARISON_T4.md`), and the slides deck builder.

## Design choices

- **One device function, three regimes.** All four questions reuse `mergePathDiagonal` from `common.cuh`, a binary search on one anti-diagonal of the Merge Path grid. Its search range is clamped to the rectangle `[max(0, diag-|B|), min(diag, |A|)]`, so it needs no square padding and no bounds checks inside the loop. It works for |A| ≠ |B|, empty arrays and ties, with A winning ties.
- **Shared memory staging.** Every kernel loads A and B into `__shared__` memory with coalesced reads, runs the random-access binary search on-chip, and writes M back with coalesced writes (paper, Section 1.4).
- **Q2a packs several pairs per block** (`chooseBatchBlockSize`), so blocks of small d still fill an SM. With 512 threads per block, 3 blocks × 512 = 1536 threads/SM on the L4.
- **Q2b sorts in a single kernel.** Each array is read from DRAM once, all ⌈log₂ d⌉ bottom-up merge passes run in double-buffered shared memory (the `s_src`/`s_dst` pointers are swapped between passes), and the result is written once.
- **Q3 uses two kernels, because blocks cannot synchronize inside one kernel.** `partitionBig_k` finds P+1 cut points (P = number of blocks), rounded to 32 elements so every write is 128-byte aligned. `mergeBig_k<T,256,5>` then merges its slice in 1280-element shared-memory windows. Z=256 and K=5 give 6 blocks/SM (100% occupancy). K is odd so the threads land in different shared-memory banks.
- **Three timers, each for a different job.** CUDA events time the kernels on their own. `WallClock` (steady_clock + `cudaDeviceSynchronize`) times the end-to-end host↔GPU pipelines. The course `timer.h` (`clock()`) times only the CPU baselines.

`docs/README.md` has the full per-file description. `docs/Everything to Know.pdf` has the measured results.

## Tests

`make verify` (`check_and_time.cu`) compares every kernel bit for bit with a CPU reference (`std::merge`, or `std::sort` for Q2b):

| Suite | What it proves |
|---|---|
| `verifyQ1` | The single-block merge is correct for every split \|A\| ∈ {0, 1, d/2, d-1, d}, for d up to 1024 including sizes that are not powers of two. |
| `verifyQ2a` | Every pair in a batch is merged, for N ∈ {1, 1000, 1001} (1001 leaves the last block partly filled), for every split and key mode. |
| `verifyQ2aGrid` | 32 blocks, the smallest grid that covers 1001 pairs of d=16, merges every pair. 31 blocks leave exactly the last 9 pairs untouched, which shows the check can fail. |
| `verifyQ2b` | The batched sort matches `std::sort` for d from 1 to 1024, including sizes that are not powers of two, on wide and duplicate-heavy keys. |
| `verifyQ3` | The two-stage merge is correct at sizes around the 1280-element window (W-1, W, W+1, 3W+17), at 1M and 10M, and at the largest d that fits in 80% of free GPU memory (capped at 2^29). |
| Key modes (`wide`, `dups`, `A<B`, `B<A`) | Ties are stable (keys in [0,3]), and the disjoint key ranges hit the edges of the clamped search. |

Output buffers are filled with a sentinel (`-1`) first, so an unwritten slot fails the check. `make sanitize` runs the same suites under `compute-sanitizer` (memcheck, racecheck and synccheck) to catch out-of-bounds reads and shared-memory races.

## Known issues and limitations

- Q1 requires d = |A|+|B| ≤ 1024 (one block). Q2a and Q2b also require d ≤ 1024.
- The Q3 check is capped at 2^29 elements so that the CPU reference fits in Colab host RAM.
- The bugs we found during development (`bugs/`) are fixed, and their reproductions are covered by `verifyQ2a` and `verifyQ2aGrid`.

## Collaborators and resources

- Green, O., McColl, R., & Bader, D. A. (2012). *GPU Merge Path: A GPU Merging Algorithm.* ICS '12.
- `timer.h` and the `testCUDA` convention come from L. A. Abbas-Turki's course material.
- Anthropic. (2026). *Claude* [Large language model] and OpenAI. (2026). *Codex / GPT-5.5* [Large language model]. We used them to plan the project, review the code, draft the documentation comments and the README, and script the benchmark runs and plots. We read and checked every kernel ourselves against the CPU reference.

## Where the code is

All code lives in `src/`. Koshik's README (`docs/README.md`) describes the kernels and the experiments. This branch keeps one codebase. We kept Koshik's kernels, because on the same T4 they were faster than our earlier kernels (see `results/COMPARISON_T4.md`), and we added our verification and timing method on top of them as `check_and_time.cu`.

## Build, check and time

Run these in `src/` on a GPU host. Pick `ARCH` from `nvidia-smi --query-gpu=name,compute_cap --format=csv` (compute capability 7.5 becomes `sm_75`).

```bash
make ARCH=sm_75 part1 part2 part3   # Koshik's experiments, unchanged
make ARCH=sm_75 verify              # edge cases for Q1, Q2a, Q2b, Q3 against std::merge / std::sort
make ARCH=sm_75 sanitize            # the same checks at small sizes under memcheck, racecheck, synccheck
make ARCH=sm_75 sweep               # warm-up + median-of-20 timing, into sweep_q1.csv ... sweep_q3.csv
```

`check_and_time.cu` includes the three part files with `P4_NO_MAIN` defined, so it checks and times the exact kernels the experiments use. It adds:

- **Edge cases.** Splits with |A| = 0, 1, d/2, d-1 and d. Sizes that are not powers of two. Heavy duplicates (keys in [0,3], where A must win ties). Every A below every B, and the reverse. Batch counts that do not fill the last block. For Q3, sizes around the 1280-element window and the largest d that fits (capped at 2^29).
- **Timing.** For each d the output is checked once, the kernel runs back to back for 3000 ms so the GPU reaches its sustained clock, and then 20 launches are timed one at a time with CUDA events. The CSV records the median, the GPU, the runtime version and a timestamp per row. Running the sweep forward and then in reverse shows whether the order of sizes affects the result.

## History

Our earlier kernels (the old `src/` and `common/`, their tests and Makefiles) were removed on this branch and remain in git history on `main` and `q3-merge-kernel`. On this branch, `src/` holds Koshik's code, `figures/` his figures, and `docs/` his README and the project brief. Their measurements stay in `results/`, with notes in `results/TIMING_NOTES.md`.

Never paste credentials, tokens or host passwords into this file or into any output you commit.

## Running everything on an L4

`scripts/run_l4.sh` builds for the L4 (`sm_89`), runs `make verify`, `make sanitize` and `./part3`, times all four questions forward and in reverse (Q3 against `thrust::merge` as well), and plots the results. It stops at the first failure and refuses to run on any GPU other than an L4. It takes about 30 to 45 minutes.

In Colab, pick Runtime > Change runtime type > L4 GPU, then run one cell:

```
!git clone -q -b unified-koshik https://github.com/alejack312/merge-path-project4.git && cd merge-path-project4 && bash scripts/run_l4.sh
```

The results land in `results/l4/` (the sweep CSVs, `run_l4.log` and `part3_l4.log`) and the figures in `results/figures/l4/`. Commit and push those two folders, or download them with `!zip -r l4.zip results/l4 results/figures/l4` and send the archive. To redraw the figures later on any machine with pandas and matplotlib, run `python scripts/plot_unified.py --gpu l4`.
