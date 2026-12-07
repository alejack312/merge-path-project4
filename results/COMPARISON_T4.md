# Comparing the two codebases on one GPU (2026-12-07)

The team ended up with two implementations of Q2a and Q3. Ours lives in `src/` (branch `q3-merge-kernel`). Koshik's lives in `Project 4/Codes/` (commit b906786 on `main`), which is `src/` on branch `unified-koshik`. His numbers were measured on an L4, and ours were measured on a T4. To compare them fairly, we built both on the same Colab T4 and ran them back to back in one session.

## Setup

- GPU: Tesla T4 (sm_75), driver 580.82.07, nvcc 13.0 V13.0.88, Colab.
- Koshik's code: `make part2 ARCH=sm_75` and `make part3 ARCH=sm_75`, run unchanged. His programs check their own output against `std::merge` (and `std::sort` for Q2b). Every row printed PASS.
- Our Q3: the existing warm sweep in `results/q3_sweep_t4_warm.csv` (merge stage only, 3000 ms warm-up, median of 20 launches).
- Our Q2a: the same binary as `results/q2a_sweep_t4_warm.csv`, rerun with `N` changed from 10000 to 50000 (edited with `sed` in the Colab copy only, not committed). `--verify` passed first, with 315 of 315 cases correct.
- Metric: kernel time divided by output elements, in ns per element. Lower is better.

The timing methods differ. Koshik averages many back-to-back launches without a warm-up phase (200 launches for Q2a). We warm the GPU for 3 s and then take the median of 20 launches. His rows are therefore noisier. Two examples: at d = 512 his int and float rows differ by 12%, and his Q3 throughput drops to about 110 GB/s between 10M and 40M and then returns to about 180 GB/s.

## Q3: one large merge

Int keys. His time includes partition plus merge. Ours is the merge stage only, because `partition_k` is not integrated yet. His partition stage costs 0.01 to 0.03 ms, so leaving ours out changes little.

| d | His (ns/elem) | Ours (ns/elem) | His speedup |
|---|---|---|---|
| 5M vs 2^22 | 0.043 | 0.082 | about 1.9x |
| 10M | 0.073 | 0.082 | about 1.1x |
| 20M vs 2^24 | 0.071 | 0.082 | about 1.15x |
| 40M | 0.070 | about 0.081 | about 1.15x |
| 60M vs 2^26 | 0.044 | 0.081 | about 1.8x |
| 100M vs 2^28 | 0.042 | 0.080 | about 1.9x |

His best throughput is about 190 GB/s, and ours is about 99 GB/s. Because of his noise, his own run puts the steady gap somewhere between 1.15x and 1.9x.

### Update: his Q3 under our warm-up protocol

We then reran his kernel (partition plus merge) under our protocol in the unified harness, on a Colab T4 on 2026-12-07 (branch `unified-koshik`, `results/unified/sweep_q3_t4.csv`, 3000 ms warm-up, median of 20 launches, forward then reverse pass). Every row was verified correct.

| d | His, warm, forward (ns/elem) | His, warm, reverse (ns/elem) | Ours (ns/elem) | His speedup |
|---|---|---|---|---|
| 2^22 | 0.048 | 0.054 | 0.082 | about 1.7x |
| 2^24 | 0.044 | 0.052 | 0.082 | about 1.6x to 1.9x |
| 2^25 | 0.044 | 0.048 | 0.082 | about 1.7x to 1.9x |
| 2^26 | 0.043 | 0.046 | 0.081 | about 1.8x to 1.9x |
| 2^28 | 0.042 | 0.042 | 0.080 | about 1.9x |
| 2^29 | 0.044 | 0.041 | not measured | |

The dip to about 110 GB/s in his own run does not appear under warm-up, so it came from his timing method rather than from the kernel. His kernel settles at 0.042 to 0.044 ns per element (about 180 to 190 GB/s) from 2^24 upward in the forward pass. The steady gap is therefore about 1.9x. The reverse pass is up to 18% slower between 2^23 and 2^26, which we cannot yet explain, and even there his kernel stays at least 1.6x faster than ours.

Other observations from his run:
- `thrust::merge` beats his two-stage merge from 10M upward (0.70 to 0.90 of his time). Expect a question about this.
- His naive one-thread-per-output merge is 7 to 8 times slower than his two-stage merge.
- Pinned memory makes his end-to-end run 3.1 times faster than pageable memory. We have no equivalent study.
- His program prints "Best configuration on L4" on any GPU, because the label is hard-coded.

## Q2a: many small merges

Int keys. Both runs use N = 50000 pairs for d up to 128. For d of 256 and above, his rows use a fixed total of 16M elements, and ours keep N = 50000.

| d | His | Ours, N = 50000 | Ours, N = 10000 | His speedup |
|---|---|---|---|---|
| 16 | 0.042 | 0.087 | 0.088 | about 2.1x |
| 32 | 0.042 | 0.091 | 0.076 | about 2.2x |
| 64 | 0.043 | 0.095 | 0.089 | about 2.2x |
| 128 | 0.047 | 0.101 | 0.089 | about 2.1x |
| 256 | 0.055 | 0.106 | 0.094 | about 1.9x |
| 512 | 0.082 | 0.109 | 0.097 | about 1.3x |
| 1024 | 0.092 | 0.118 | 0.103 | about 1.3x |

We first suspected that our N = 10000 runs left the GPU partly idle. The N = 50000 rerun rules that out. Our time per element stays between 0.09 and 0.12 ns whatever N is, so the gap comes from the kernels.

Correction, made after reading his source: his Q2a kernel uses the same algorithm as ours. Each thread runs one diagonal binary search in shared memory and writes one output. An earlier version of this note guessed that he did fewer searches per output. That is true of his Q3 kernel only. For Q2a the visible difference is the block size. He launches 512 threads per block for d up to 512, and we launched 1024. On the T4 (1024 threads per SM at most) that allows two blocks per SM instead of one, so one block can compute while the other waits at its barrier. This explanation is unverified, since we have not profiled either kernel.

## What each codebase has that the other does not

His:
- About 2 times faster on Q2a, and about 1.9 times faster on Q3 once both are warmed up, on the same GPU. (Q2a uses the same algorithm with a smaller block size. Q3 uses a sliding window with 5 outputs per thread.)
- A complete Q1 and Q2b, plus Thrust baselines, a naive-kernel comparison, and a memory-placement study.

Ours:
- `size_t` indices, verified up to d = 2^28 against `std::merge`.
- Zero errors from compute-sanitizer memcheck, racecheck and synccheck on Q2a and the Q3 merge kernel.
- A documented warm-up timing protocol with forward and reverse passes and a clock log (`results/TIMING_NOTES.md`).

## Open question for the team

On speed and coverage, his codebase is the stronger one to submit. Ours has the stronger verification and timing method, and we can already explain it. The decision is for both of us to make. Whichever code we submit, both presenters need to be able to explain it without help in the Q&A.

## Reproducing

The commands are in the Colab notebook cells that start with `make part3`, `make part2` and `rm -rf q2`. Raw output was not saved to the repository.
