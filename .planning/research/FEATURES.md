# Feature Landscape

**Domain:** Graded CUDA course project (HPCA Project 4, "Merge big and batch sort small"), Sorbonne UM5IN952
**Researched:** 2026-11-28
**Sources:** Proj2026.pdf p.1 (guidelines) and pp.6-8 (section 4), read directly. PROJECT.md. GPU-algorithm claims (Green et al. 2012, Thrust/CUB behavior, bank conflicts) are from training knowledge and marked where they matter. No web verification was done in this pass.
**Overall confidence:** HIGH for spec-derived items, MEDIUM for differentiator value (it depends on what the instructor rewards, which the PDF doesn't say).

"Features" here means graded deliverables plus the experiments and analyses that strengthen them. Grading has three parts (p.1): **code quality (readable, commented), the oral presentation, and answers to questions.** Points: Q1 = 8, Q2a = 4, Q2b = 4, Q3 = 4.

## Spec facts that constrain everything (verified from the PDF)

- **Results slide count: more than 4 and fewer than 7, so 5 or 6 slides.** PROJECT.md says "4–7", which is wrong. Exactly 4 or exactly 7 breaks the rule. Fix this in requirements.
- Talk length without questions is 8-10 min: 6-7 min results, 2-3 min code. Speaking time must be split evenly, otherwise all questions go to whoever spoke least.
- Q2a: `threadsPerBlock` is a multiple of d and "smaller than 1024". Use `(1024/d)*d`. numBlocks is "an arbitrary sufficiently big number", so the kernel must stay correct when numBlocks*blocks-worth of pairs is more or less than N. That means a grid-stride loop or a guard `gbx < N`.
- Q2a explicitly asks you to explain **why** `Qt`, `tidx` and `gbx` matter. That explanation is graded: `Qt` is the pair slot within the block, `tidx` is the diagonal index within the pair, and `gbx` is the global pair index.
- Algorithm 2 as printed has a likely typo: `Q_x ≤ B` should be `Q_x ≤ |B|`. Also check the boundary `i > |A|` against `i ≥ |A|` with a test where i = |A|. Expect to be asked about this; confirm with tests, not by reading.
- Q3 has to be **two separate stages**: partition (find the split points of the merge path at block boundaries), then merge (each block merges its own window). A single flat `idx`-based kernel is called "suboptimal" in the PDF, so building only that one misses the point of the question.

## Table Stakes

Missing any of these costs points directly.

| Feature | Why Expected | Complexity | Notes |
|---------|--------------|------------|-------|
| `mergeSmall_k`: one block, one thread per diagonal, binary search (Algorithm 2), \|A\|+\|B\| ≤ 1024 | Q1, 8 pts, the biggest item | Med | Load A and B into shared memory first (≤ 1024 ints = 4 KB). Test the edge cases: \|A\|=0, \|B\|=0, all A < all B, duplicates/equal keys, \|A\|≠\|B\|, d=1, d=1024 |
| CPU reference (Algorithm 1 and `std::sort`) plus a randomized checker that compares exact output | Core Value; correct beats fast | Low | Shared header. Run many random seeds and sizes, and include the adversarial cases above |
| `mergeSmallBatch_k` using `Qt`/`tidx`/`gbx`, N ≥ 1000 pairs, any d ≤ 1024 | Q2a | Med | Pairs live in shared memory, partitioned per `Qt`. Pick the data layout (contiguous `A_i‖B_i` with \|A_i\| given) and document it. Must handle d that doesn't divide 1024 (e.g. d=100 gives 10 pairs and 1000 threads per block) |
| Written explanation of why the indices are needed | Explicitly asked in Q2a | Low | One slide or code comment, plus a small diagram showing which threads belong to which pair |
| `sortSmallBatch_k`: sort N arrays of size d ≤ 1024 | Q2b | Med-High | The natural design reuses Q2a: a bottom-up merge sort inside shared memory, with log2(d) rounds of merge path at widths 1,2,4,… plus `__syncthreads` between rounds. Non-power-of-two d needs ragged last runs |
| Multi-block merge: partition kernel (one binary search per block boundary) then merge kernel (each block merges a window of about blockDim elements, ideally staged through shared memory) | Q3 | Med-High | d large enough to fill the GPU (≥ 10^6 up to 10^8 or more). Partition output is (a_start, b_start) per block |
| Timing harness: CUDA events, warm-up, repeated runs (median), CSV | "Study execution time with respect to d" in Q2a, Q2b, Q3 | Low | Report kernel-only time. Optionally also with H2D/D2H copies, labeled separately. Use one GPU for everything and name it on the slides |
| Time-vs-d plots for Q2a, Q2b, Q3 | Explicitly asked | Low | Q2a/Q2b: sweep d over {2,4,…,1024} plus some non-powers of two, at fixed N (e.g. 10^4 to 10^5). Q3: log-log sweep of d over 10^3 to 10^8 |
| An explanation of each curve (why it has that shape) | Answering questions is graded | Low-Med | E.g. Q2a: time per element is flat while blocks stay full, and occupancy changes when d doesn't divide 1024. Q2b: grows like d·log d. Q3: linear once the GPU saturates, with launch overhead dominating at small d |
| Readable, commented code, one `.cu` per question, plus a README with build and run steps | Code quality is graded | Low | Comment every boundary case of the binary search |
| 5-6 results slides plus 2-3 min of code slides, rehearsed with an even split | Presentation rules | Low | See the slide plan below |

## Differentiators

These are ranked by value per hour, given the time left (11 days to submission). Do 1-4. Do 5-7 only if the earlier work is finished.

| # | Feature | Value Proposition | Complexity | Notes |
|---|---------|-------------------|------------|-------|
| 1 | **Effective bandwidth (GB/s) next to time**, with a line for the device's peak or the `cudaMemcpy` D2D bandwidth | Turns "time vs d" into "how close to the hardware limit". Merging is memory-bound, so this is the honest metric | Low | Merge traffic = 2·d·sizeof(int) bytes (read plus write). Measuring a D2D `cudaMemcpy` gives a practical ceiling with no spec lookups |
| 2 | **Thrust baseline** (`thrust::merge` for Q3, segmented `thrust::sort`/`cub::DeviceSegmentedSort` for Q2b) | Puts our numbers in context. The scope already allows it as a timing baseline only | Low | Just a line on the existing plots. Being slower than Thrust is fine as long as we can explain why (vectorized loads, register blocking) |
| 3 | **Throughput normalization**: plot ns per element (or elements/s), not only raw time | Makes the batch curves readable. A flat line means linear scaling, which a raw-time plot hides | Low | Free once the CSV exists |
| 4 | **Correctness evidence slide**: number of random tests, edge cases covered, stability check (equal keys take A first) | Core Value. Answers "how do you know it's correct?" in advance | Low | Stability: Algorithm 2 sends ties to A when `A[Qy] ≤ B[Qx]`, so the merge is stable. Test it with key-index pairs on the host side, or tagged ints |
| 5 | **Shared memory vs global memory variant** of Q1/Q3 merge (one plot) | Shows *why* staging into shared memory matters. A natural question to expect | Med | Q3 is the most interesting case: coalesced loads into shared memory, then merge-path searches in shared memory |
| 6 | **Q3 work-per-thread sweep** (elements per thread E = 1, 4, 8, 16) or block-size sweep | Shows understanding of the partition granularity tradeoff from Green et al.: fewer partitions means less search overhead, and more registers per thread means more ILP | Med | Only if Q3 base is done by ~3 Dec |
| 7 | **Partition-cost breakdown for Q3** (partition kernel time vs merge kernel time) | Shows the partition stage is cheap (O(p log d)), which justifies the two-stage design asked in the PDF | Low | Stacked bar. Cheap to add once there are two kernels |
| 8 | Bank-conflict discussion (Nsight Compute `l1tex__data_bank_conflicts_pipe_lsu_mem_shared`) | Deep, but binary-search access patterns are data-dependent, so the result is noisy and takes long to explain | Med-High | Mention in a sentence if asked. Don't build a slide on it |
| 9 | Q2b comparison: merge-sort rounds against a simpler in-block bitonic sort | Shows a design alternative | Med | Likely too much for the time available |

## Anti-Features

| Anti-Feature | Why Avoid | What to Do Instead |
|--------------|-----------|-------------------|
| Using Thrust/CUB inside a graded kernel | The subject asks for our own kernels | Library calls only in a separate baseline function, labeled as such |
| A single flat-index multi-block merge as the Q3 answer | The PDF calls it suboptimal and asks for partition then merge | Optionally keep it as a comparison line, but the answer is the two-stage version |
| A full roofline model (FLOP/byte, ridge point) | Merge has almost no arithmetic, so a roofline collapses to "memory-bound", which is a single sentence. Effective bandwidth already says this | GB/s against copy bandwidth (differentiator 1) |
| Generic templates for key types, key-value pairs, multi-GPU, streams/overlap | Out of scope in PROJECT.md. Adds code-review surface for zero points | `int` keys only. Mention as future work at most |
| Large-scale autotuning frameworks or config files | Scope creep. Graders read the code | Hard-coded sweeps in a script that writes CSV |
| Merge sort of one big array (combining Q2b and Q3) | Not asked. Tempting, but it eats the time budget | Mention as "the natural next step" on the conclusion slide |
| Timings taken on mixed GPUs, or including the first (cold) launch | Makes the plots meaningless and draws questions | One GPU, warm-up, median of ≥ 10 runs |
| 7 or more results slides, or exactly 4 | Breaks the "more than 4, fewer than 7" rule | 5 or 6 |

## Feature Dependencies

```
CPU reference + checker ──► every kernel (nothing counts until verified)
Timing harness + CSV ──► all plots, bandwidth, baselines
Q1 mergeSmall_k (device merge-path search function) ──► Q2a (same search, offset by Qt/gbx)
Q2a batch merge ──► Q2b sort (log2 d rounds of batched merges inside one block)
Q1 device search function ──► Q3 partition kernel (same diagonal search on global arrays)
Q3 partition ──► Q3 merge stage
Plots ──► slides; correctness tests ──► correctness slide
```

Key design implication: write the diagonal binary search **once** as a `__device__` function `(A, |A|, B, |B|, diag) -> (a_idx, b_idx)` and reuse it in Q1, Q2a, Q2b and Q3. It is a single function to test, and the code slide explains all four questions with it.

## MVP Recommendation

Order: checker + harness → Q1 (8 pts, and it unblocks the rest) → Q2a → Q3 → Q2b → plots → differentiators 1-4 → slides. Q2b and Q3 are each worth 4 pts. Q3 comes before Q2b here only because it reuses the Q1 search directly and is less risky. Swap them if Koshik already has Q2b code.

Defer: differentiators 5-9 until all four kernels pass the checker and have plots, which in practice means by about 5 Dec.

## Results Talk Plan (5-6 results slides, 6-7 min, about 1 min per slide)

1. **Merge path in one picture + Q1 result**: grid/diagonal figure, correctness evidence (tests, edge cases, stability). Q1 has no timing requirement, so this slide is for showing it is correct.
2. **Q2a: why Qt/tidx/gbx** (thread-to-pair mapping diagram) plus a time-vs-d plot (with ns/element on a second axis or panel). Explain the sawtooth or occupancy steps where d doesn't divide 1024.
3. **Q2b: batch sort time vs d**, with a d·log d reference curve and, if done, the segmented-sort baseline from CUB/Thrust.
4. **Q3: two-stage design diagram** (partition splits, then per-block windows) plus a partition/merge time breakdown.
5. **Q3: time and GB/s vs d (log-log)**, with the copy-bandwidth ceiling and the `thrust::merge` baseline. Show the saturation point where the GPU fills.
6. (Optional) **Takeaways**: what scales linearly, what limits us (memory bandwidth, occupancy), what we would do next.

Code part (2-3 min, separate from the results count): the shared `__device__` search function, the Qt/tidx/gbx indexing, and the Q3 partition kernel. Split the slides so each partner presents the questions they own (P1: Q1, Q2b, Q3 partition. P2: Q2a, Q3 merge, measurement), which keeps speaking time even.

## Gaps / Open Questions

- Which GPU (and its peak bandwidth) will be used. This affects differentiator 1 and every plot.
- Whether the instructor counts the code slides inside the 4-7 rule. The PDF says the rule applies to slides "dedicated to presenting results", so code slides are separate (MEDIUM confidence).
- The status of Koshik's existing code. It may change the build order.
