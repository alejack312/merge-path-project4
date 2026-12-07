# Merge Big and Batch Sort Small (HPCA Project 4)

CUDA implementations of GPU Merge Path (Green, McColl & Bader, ICS 2012).
Team: Koshik Seeburrun, Alejandro Jackson. Sorbonne Universite, UM5IN952.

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
