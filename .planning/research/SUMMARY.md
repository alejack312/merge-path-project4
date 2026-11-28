# Project Research Summary

**Project:** Merge Big and Batch Sort Small (HPCA Project 4, GPU Merge Path)
**Domain:** Graded CUDA course project (Sorbonne UM5IN952)
**Researched:** 2026-11-28
**Confidence:** MEDIUM-HIGH

## Executive Summary

The project is four CUDA kernels built on one primitive: the merge-path diagonal binary search (Algorithm 2 of Proj2026.pdf). Q1 merges one pair in a single block (8 pts). Q2a merges many small pairs in one launch using the Qt/tidx/gbx indexing (4 pts). Q2b sorts many small arrays by running batched merges at widths 1, 2, 4, … (4 pts). Q3 merges one large pair in two stages: partition, then merge (4 pts). The search is written once as a `__host__ __device__` function, checked exactly against a CPU reference, and reused by all four kernels. Grading covers code quality, the talk and the Q&A, so correctness evidence and an explanation of each timing curve count as much as raw speed.

Recommended approach: compile with plain `nvcc -O3 -std=c++17 -lineinfo -arch=sm_XX` in notebook cells, plus a Makefile with the same flags; no CMake. Time kernels with CUDA events only (not `timer.h`, which measures CPU time with `clock()`): warm-up runs, the median of 20 runs, CSV output, one GPU for everything. Plot with pandas/matplotlib. Thrust and CUB appear only as labelled baselines.

The main risks are logistics rather than algorithms. There is no local GPU, 11 days remain before submission (9 Dec 2026), the internal milestones have passed, and Koshik's code has not been merged. The costly algorithmic risks are mis-transcribed Algorithm 2 bounds, an inconsistent tie rule, and barriers inside divergent code in the batch kernels. A day-1 environment check, a strict edge-case suite and a single shared search function cover them.

## Resolved Conflicts (binding decisions)

| Issue | Decision | Why |
|-------|----------|-----|
| Tie-breaking | One rule everywhere: A wins equal keys (`A[i] <= B[j]` takes A), as in Algorithm 2. The same rule applies to the Q3 partition, the in-tile merge and every Q2b round. The CPU oracle is `std::merge`, which is stable and takes A first. A literal Algorithm 1 takes B on ties, so it is not the oracle; use it on the slides only. | Mixing `<` and `<=` duplicates or drops elements where tiles meet. Verify the output multiset with keys drawn from 0..3. |
| threadsPerBlock for d = 1024 | `tpb = (1024/d)*d`, which gives 1024 for d = 1024. Read the PDF's "smaller than 1024" as ≤ 1024 and say so on the slide. | 1024 is the only multiple of d that fits in a block. |
| Build order | Harness and Q1 first. Once Q1 passes the edge-case suite, Q3 runs in parallel with Q2a → Q2b. | Q3 depends only on diagSearch. |
| Results slide count | 5 or 6 ("more than 4, fewer than 7"). Code slides are counted separately (MEDIUM). | PDF p.1 |

## Key Findings

### Recommended Stack
- nvcc at the course GPU's installed version, 12.x or 13.x. CUDA 13 drops compute capability < 7.5, so a V100 or Pascal GPU needs 12.x. Log `nvcc --version` in the CSV.
- `-arch=sm_XX` matched to the GPU (`nvidia-smi`; a T4 is sm_75). Never time a `-G` build.
- CUDA events for kernel-only timing, a `CUDA_CHECK` macro, and `compute-sanitizer` (memcheck, racecheck, synccheck) run once on each kernel.
- `std::mt19937` with a logged seed, `std::merge` and `std::sort` as references, exact comparison.
- Python with pandas and matplotlib in `plot.py`.
- Baselines: `thrust::merge` for Q3, `cub::DeviceSegmentedSort` for Q2b. Check the headers compile on the target GPU.

### Expected Features
**Must have:**
- Q1 `mergeSmall_k` with shared-memory staging
- CPU reference plus a random and edge-case checker
- Q2a with a grid-stride or guarded gbx loop, and a written explanation of Qt/tidx/gbx
- Q2b as a shared-memory ping-pong merge sort
- Q3 as `partition_k` + `mergeLarge_k`
- Timing harness writing CSV
- Time-vs-d plots for Q2a, Q2b and Q3, with each curve explained
- One `.cu` file per question, plus a README
- 5–6 results slides with an even speaking split

**Should have (best value per hour first):** GB/s compared with device-to-device memcpy bandwidth; Thrust/CUB baselines; ns/element; a correctness-evidence slide covering stability; a Q3 breakdown of partition vs merge time.

**Defer or won't do:** shared- vs global-memory variant; items-per-thread sweep (only if Q3 is done by about 3 Dec); bank-conflict profiling; bitonic comparison; roofline; templates, key-value pairs or multi-GPU; sorting one big array.

### Architecture Approach
`common/` (cuda_utils.h, merge_path.cuh, cpu_ref.h, data_gen.h, timer.h), `src/q1..q3*.cu` and `scripts/plot.py`. The search lives only in `merge_path.cuh`, header-only and `__forceinline__`, so no `-rdc` is needed. Keep a literal Algorithm 2 transcription for Q1 and cross-check it against the compact lo/hi form.
1. diagSearch: maps a diagonal to its (a, b) split, with A winning ties.
2. Groups of d threads: Qt = tid/d, tidx = tid - Qt*d, gbx = Qt + blockIdx.x*(blockDim.x/d), with a grid-stride loop over gbx.
3. Ping-pong sort (Q2b): log2(d) rounds over two shared buffers, a barrier between rounds in uniform control flow, and a shorter last run when d is not a power of two.
4. Two-stage Q3: aSplit[b] = diagSearch(b*T), with aSplit[last] = nA. Each block loads its window into shared memory and merges it locally. Time the two stages separately.

### Critical Pitfalls
1. Mis-transcribing Algorithm 2: `Qx ≤ |B|`; K = (i-|A|, |A|) when i > |A|; keep the short-circuit order; guard i < |A|+|B|. An off-by-one makes the kernel hang.
2. Tie rule and degenerate inputs. Test |A|=0, |B|=0, all A < all B and the reverse, all keys equal, keys in 0..3, sizes {1, 31, 32, 33, 511, 512, 1023, 1024}, and uneven splits.
3. An early `return` before `__syncthreads()` in Q2a or Q2b. Predicate the work instead.
4. Batch indexing edge cases: N = 1001, d ∈ {3, 100, 1000}, numBlocks both too small and too large.
5. Q3 tile boundaries (errors show up at multiples of T) and overflow. Use size_t offsets and byte counts, and cap d using cudaMemGetInfo.
6. Benchmark hygiene: warm-up, CUDA events, kernel-only time, at least 10 runs, GPU name in the CSV, and one correctness check per timed configuration.

## Implications for Roadmap

- **Phase 0, environment and code inventory (28–30 Nov):** a hello-kernel and one timing run on the chosen GPU (record sm_XX, nvcc version and GPU name); inventory Koshik's code and merge it; check the CUB header compiles. Warning sign: no GPU run by 30 Nov.
- **Phase 1, harness and Q1 (by 1 Dec):** common/, merge_path.cuh, mergeSmall_k, the edge-case suite, and a clean sanitizer run.
- **Phase 2a, Q2a then Q2b (parallel track A, 2–5 Dec):** batch merge with the index explanation, then batch sort, with d sweeps written to CSV.
- **Phase 2b, Q3 (parallel track B, 2–5 Dec):** partition_k + mergeLarge_k, tile-boundary and duplicate tests, a sweep from 2^16 to about 2^28, per-stage timings, and the thrust::merge baseline. Fallback: partition plus a global-memory merge, verified and presented honestly. Agree the aSplit[] interface early.
- **Phase 3, measurement and plots (5–6 Dec, code freeze about 6 Dec):** one scripted sweep on one GPU in a single session; plot.py producing time, ns/element and GB/s; baselines; README.
- **Phase 4, slides and rehearsal (6–9 Dec; submit 9 Dec, talk 10 Dec):** 5–6 results slides plus 2–3 minutes of code slides, a named speaker for each slide, and two timed rehearsals.

### Research Flags
- Needs research: Phase 0 (GPU model, CUDA version and CUB header unknown) and Phase 2b (re-read Green et al. before quoting it).
- Standard patterns: Phases 1, 2a, 3 and 4.

## Confidence Assessment
| Area | Confidence | Notes |
|------|------------|-------|
| Stack | MEDIUM-HIGH | Checked against NVIDIA release notes; the GPU is still unknown |
| Features | HIGH (spec) / MEDIUM (value of the extras) | Read from PDF pp. 1 and 6–8 |
| Architecture | MEDIUM-HIGH | Code sketches have not been compiled |
| Pitfalls | MEDIUM-HIGH | Algorithm 2 items HIGH; CUDA behaviour MEDIUM |

### Gaps to Address
- GPU model, compute capability, CUDA version and peak bandwidth (Phase 0)
- What Koshik's existing code contains
- Whether code slides count toward the 5–6 results-slide limit
- PDF typos (`i > |A|` vs `≥`, `Qx ≤ B`): confirm them by testing and prepare an answer for Q&A
- Timing uses a fixed d/2 split while correctness tests use random splits; say so in the README

## Sources
- HIGH: Proj2026.pdf §4 pp. 6–8 and p. 1; PROJECT.md
- MEDIUM: NVIDIA blog and CUDA 13.0 release notes; Green et al., ICS 2012; Odeh et al., IPDPSW 2012; CUDA Programming Guide and Best Practices Guide
- LOW: ModernGPU and CUB design notes; Tom's Hardware

---
*Research completed: 2026-11-28. Ready for roadmap: yes*
