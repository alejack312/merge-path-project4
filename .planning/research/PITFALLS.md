# Pitfalls Research

**Domain:** CUDA Merge Path (single-block, batched, batch-sort, multi-block partitioned merge) for a graded course project
**Researched:** 2026-11-28
**Confidence:** MEDIUM-HIGH. Algorithm pitfalls come from reading Algorithm 2 in Proj2026.pdf pp. 6-8 directly (HIGH). The CUDA semantics (`__syncthreads`, bank conflicts, event timing) are standard CUDA Programming Guide / Best Practices material, but I did not re-fetch those docs in this session, so treat them as MEDIUM. The project risks come from PROJECT.md (HIGH).

Coordinate convention used below follows the subject: Q = (Qx, Qy), where **Qx indexes B (column)** and **Qy indexes A (row)**. K is the low point and P is the high point of diagonal k.

## Critical Pitfalls

### Pitfall 1: Mis-transcribing Algorithm 2's branch and bounds

**What goes wrong:**
- The subject writes `if i > |A|`. Swapping it for `>=` still works, because at i = |A| both branches give K = (0,|A|) and P = (|A|,0). The real danger is the else branch for large i. When i > |A| you must use K = (i-|A|, |A|), not (0,i), or you index A[i-1] beyond |A|.
- `Qx ≤ B` in the PDF means `Qx <= |B|`, not a comparison against an element of B.
- `offset = abs(Ky-Py)/2` is integer division. With offset = 0 the loop must still terminate, and Algorithm 2 relies on the K/P updates `(Qx+1, Qy-1)` and `(Qx-1, Qy+1)` for that. Typing `Qy+1` where `Qy-1` belongs produces an infinite loop, which looks like a GPU hang or a "launch timed out" error.
- **Operand order of the short circuit matters.** `Qy == |A| || Qx == 0 || A[Qy] > B[Qx-1]` must be evaluated in exactly that order, or you read A[|A|] or B[-1] out of bounds. Also, nothing in Algorithm 2 checks i < |A|+|B|. Guard with `if (i < |A|+|B|)` when the block has more threads than outputs.

**Why it happens:** The pseudocode is dense, uses (x,y) = (B-index, A-index) in reverse of the usual "i for A" intuition, and abbreviates |B| as B.

**How to avoid:** Transcribe Algorithm 2 literally first, with a comment per line citing the PDF line, and test it before optimizing. Wrap the search in a `__device__` function `mergePathSearch(A,nA,B,nB,diag) -> (ai,bi)` that you can also compile and test as host code (`__host__ __device__`) on the CPU.

**Warning signs:** The kernel hangs or hits a watchdog timeout; `compute-sanitizer` reports out-of-bounds reads; the last element of M is wrong.

**Phase to address:** Q1 (mergeSmall_k), before any batching.

---

### Pitfall 2: Untested degenerate shapes (|A| = 0, |B| = 0, all-A < all-B, and the reverse)

**What goes wrong:** The search reads A[0] when |A| = 0, or the path hugs one edge and the boundary conditions never fire in random tests. For d = 1 or |A|+|B| = 1, a one-thread launch may break the shared-memory staging logic.

**How to avoid:** The correctness harness must include fixed edge cases: (0,n), (n,0), (1,1), all of A below B, all of A above B, interleaved, all keys equal, and sizes {1, 2, 31, 32, 33, 511, 512, 1023, 1024}. It must also cover uneven splits, e.g. |A| = 1 and |B| = d-1. Random tests with |A| = |B| = d/2 alone will miss bugs.

**Warning signs:** Tests pass only with balanced splits.

**Phase to address:** Harness phase (shared header), applied to Q1, Q2a and Q3.

---

### Pitfall 3: Duplicate keys and tie-breaking

**What goes wrong:** Algorithm 2 takes A on ties: `A[Qy-1] <= B[Qx]` makes the path go down (take A) before an equal B, and the output selects A when `A[Qy] <= B[Qx]`. Algorithm 1, however, takes A only when `A[i] < B[j]`, so it takes **B on ties**. On plain `int` keys the outputs are identical, so tests pass. But if you mix conventions *inside* the search (for example `<` in one condition and `<=` in another), two adjacent threads can both pick the same element, or skip one, whenever there are duplicates. The result is a wrong multiset that only shows up on data with many duplicates.

**How to avoid:** Use one convention everywhere: "A wins ties", the stable merge. Test with keys drawn from a tiny range (e.g. 0..3) so that duplicates dominate. Verify the multiset (sorted output equals std::sort of the concatenation), not just sortedness. Mention stability in the slides as a question-ready talking point.

**Warning signs:** Tests pass on `rand()` keys over the full int range and fail on `rand()%4`.

**Phase to address:** Q1. Re-check in Q3, where the partition search and the per-block merge must use the same tie rule.

---

### Pitfall 4: Batched indexing (Qt / tidx / gbx) when d does not divide blockDim or the last block is partial

**What goes wrong:**
- `Qt = threadIdx.x/d` is the local pair index in the block, `tidx` is the diagonal within the pair, and `gbx = Qt + blockIdx.x*(blockDim.x/d)` is the global pair index. If blockDim.x is not a multiple of d, the trailing `blockDim.x % d` threads get a Qt whose pair is incomplete, and they write into the next block's pair. The subject requires a multiple, so enforce it with a host-side assert: `tpb = (1024/d)*d`.
- **The "<1024" wording vs d = 1024:** the PDF says threadsPerBlock is "smaller than 1024", yet d ≤ 1024. For d = 1024 the only multiple is 1024 itself, which is the hardware maximum and is allowed. Note this interpretation explicitly.
- For a non-power-of-two d (e.g. 1000), tpb = 1000 leaves part of a warp idle. That is fine, but `blockDim.x/d` must be computed as an int.
- **N not a multiple of pairs-per-block:** you need `if (gbx >= N) return;`. And if you `return` before a `__syncthreads()`, you get Pitfall 5.
- **"Any sufficiently large numBlocks":** if numBlocks*(tpb/d) > N, the extra blocks must do nothing. If it is smaller, you need a grid-stride loop over gbx, or you silently skip pairs. The subject says "arbitrary sufficiently big", so use either the guard or a grid-stride loop and say which in the slides.
- **Data layout:** each pair's A_i and B_i must be addressed by gbx with a fixed split. Decide the |A_i| vs |B_i| split, either fixed at d/2 or variable via an offsets array. A variable split needs per-pair sizes; mixing these up merges the wrong slices.

**How to avoid:** Write the index derivation on a slide (this is "explain why the indices are needed", worth 4 points). Test d values that are both powers and non-powers of two (e.g. 3, 100, 1000), N values that are not multiples of pairs-per-block (e.g. 1001), and numBlocks both above and below N/(tpb/d).

**Warning signs:** The first N-1 pairs are correct and the last is garbage; results change with numBlocks.

**Phase to address:** Q2a. Q2b reuses the same indexing.

---

### Pitfall 5: `__syncthreads()` in divergent code (early return)

**What goes wrong:** Calling `if (gbx >= N) return;` or `if (i >= |A|+|B|) return;` before a barrier that follows a shared-memory load is undefined behavior. It may hang, appear to work, or corrupt data, depending on architecture. Since Volta, a barrier does not have to be reached by exited threads in practice, but the CUDA guide still says behavior is undefined if the barrier is conditional and not reached by every thread of the block. Do not rely on it.

**How to avoid:** Use predicated work, not early exit: `bool active = ...;` then load if active, `__syncthreads()` unconditionally, compute if active. In sortSmallBatch_k, which does log2(d) merge rounds, the barrier between rounds must sit in uniform control flow, and the loop bound must be uniform across the block (derived from d, not per-thread).

**Warning signs:** It works on one GPU or block size and hangs or fails intermittently on another; `compute-sanitizer --tool synccheck` reports errors.

**Phase to address:** Q1 (pattern), Q2a/Q2b (where it actually bites).

---

### Pitfall 6: Shared-memory sizing and staging races

**What goes wrong:**
- A static `__shared__ int s[2048]` works for Q1 (|A|+|B| ≤ 1024 needs at most 1024 ints of input plus 1024 of output, i.e. 8 KB). In Q2a a block holds tpb/d pairs, so it needs tpb ints of input, and the same again if you stage output. Sizing per pair instead of per block overflows silently into neighbouring pairs.
- Dynamic shared memory: forgetting the third launch parameter gives 0 bytes, and the kernel reads garbage without any error.
- Ping-pong buffers in sortSmallBatch_k: reading and writing the same buffer in one round is a race. Use two buffers and swap, with a barrier between rounds. 2×1024 ints = 8 KB per block, which is fine. Default per-block shared memory is 48 KB; exceeding it needs an opt-in attribute.

**How to avoid:** Compute bytes on the host as `tpb * sizeof(int) * buffers`, pass it as the dynamic size, and assert ≤ 48 KB.

**Phase to address:** Q1, Q2a, Q2b.

---

### Pitfall 7: Multi-block partition boundaries (Q3)

**What goes wrong:**
- Partition stage: block b searches diagonal `b*tileSize` (clamped to |A|+|B|) and writes (ai, bi). The last block must use diagonal |A|+|B| exactly, or the tail is dropped. Off-by-one here loses or duplicates elements at tile seams.
- Using `idx = threadIdx.x + blockIdx.x*blockDim.x` in a naive single-stage kernel, where every thread binary-searches global memory, is the "suboptimal" approach the subject explicitly calls out. Doing only that forfeits the point of Q3.
- Running both stages in one kernel without grid-wide synchronization is a race. Use two kernel launches (partition, then merge), or cooperative groups. Two launches is simpler and is what the subject describes.
- Inside a tile, the per-block merge needs its local sub-arrays A[ai_b .. ai_{b+1}) and B[bi_b .. bi_{b+1}), whose lengths vary per block. The tile is always exactly tileSize outputs, but the A/B split is not, so shared-memory loads must use the actual lengths.
- Tie rules differ between the partition search and the in-tile merge (see Pitfall 3).

**How to avoid:** Test with d not a multiple of tileSize, d < tileSize, and heavy-duplicate data spanning seams. Verify the full output against std::merge.

**Warning signs:** Errors cluster at indices that are multiples of tileSize.

**Phase to address:** Q3.

---

### Pitfall 8: Integer overflow for large d and batched offsets

**What goes wrong:** In Q3, d large enough to saturate the GPU means roughly 10^8 to 10^9 elements. `int` indices overflow at 2^31. `blockIdx.x*blockDim.x` is computed in unsigned int, and `gbx*d` overflows when N*d > 2^31 (e.g. N = 10^7, d = 1024). `(lo+hi)/2`-style midpoint sums also overflow near 2^31. Byte counts in `cudaMalloc(n*sizeof(int))` overflow if n is int and the multiplication happens in int.

**How to avoid:** Use `size_t` / `long long` for global offsets and byte counts. Cast before multiplying: `(size_t)gbx*d`. Keep `int` for in-block indices (≤ 1024). Cap the Q3 sweep by GPU memory: three arrays × 4 B × d must fit, i.e. d ≈ 2.5×10^8 on an 8 GB T4/Colab card even with headroom questioned. Check `cudaMemGetInfo`.

**Warning signs:** Correct up to some size, then garbage or illegal-address errors; negative sizes in printouts.

**Phase to address:** Q3 and the harness (allocation helpers).

---

### Pitfall 9: Benchmarking errors

**What goes wrong:**
- **Timing the first launch:** context creation, module load and JIT (if no SASS was built for the GPU's arch) inflate the first measurement. Compile with `-arch=sm_XX` matching the remote GPU (e.g. sm_75 for T4) and do 1-3 warm-up launches.
- **Not synchronizing:** host timers around an async launch measure only the launch overhead. Use cudaEvents (record start, launch, record stop, `cudaEventSynchronize(stop)`), or `cudaDeviceSynchronize()` before reading a host timer.
- **Timing host copies with the kernel:** H2D/D2H dominate at small d and hide the kernel's scaling. Report kernel-only time, and optionally transfers separately, labeled clearly.
- **Too few repetitions:** single runs at tiny d are noise-dominated (a few µs). Use median or mean of ≥ 10-100 reps, and report the spread.
- **Wrong or unfair baseline:** compare against CPU std::merge / std::sort only with the caveat that CPU vs GPU is apples-to-oranges. Better GPU baselines are thrust::merge / thrust::sort (or cub segmented sort for Q2b), used only as baselines per PROJECT.md. Don't compare runs from different GPUs (Colab assigns varying cards; record `nvidia-smi` / `cudaGetDeviceProperties` name in each CSV).
- **Errors silently ignored:** a failed launch "runs" in 0.01 ms. Check `cudaGetLastError()` after each launch and validate output for at least one rep per configuration.
- **What is d on the x-axis:** for Q2a/Q2b, plot per-pair d with N fixed, and report time per element or throughput too. Total time grows with d trivially, so the explanation needs throughput and occupancy (tpb/d pairs per block, idle threads for awkward d).

**How to avoid:** One shared `timeKernel(lambda, reps, warmup)` helper in the harness; CSV columns `gpu,question,d,N,tpb,reps,median_ms,min_ms,correct`.

**Warning signs:** Times that don't change with d; the first data point is an outlier; 0.00 ms readings.

**Phase to address:** Harness/measurement phase (P2 owner), before Q2a timing.

---

### Pitfall 10: Project-level risks (no local GPU, 11-day window, speaking balance)

**What goes wrong:**
- **No local GPU:** every edit-compile-test cycle goes through a remote machine or Colab. Sessions disconnect, the GPU type changes between sessions (T4 vs L4 vs A100), and quotas run out near deadlines. Debugging hangs remotely is slow.
- **Timeline:** today is 28 Nov; code and slides are due 9 Dec and the talk is 10 Dec. All four internal Q milestones have passed, and Koshik's existing code is unmerged, so there is a duplication risk.
- **Speaking time:** uneven speaking sends all questions to the partner who spoke less, which hurts a grade that partly rests on Q&A. Owners split Q1/Q2b/Q3-partition (P1) vs Q2a/Q3-merge/measurement (P2). Each person must be able to answer questions on the *other's* kernels too.

**How to avoid:**
- Day 1: confirm the GPU environment works end to end (hello-kernel, nvcc version, GPU name, a timing run) and decide on one machine for all final timings. Keep a CPU-side `__host__ __device__` test path so logic bugs are caught without a GPU.
- Day 1: sync with Koshik and inventory his code before writing anything.
- Order by points and dependency: Q1 (8 pts) → harness → Q2a → Q2b → Q3. Freeze code around 6 Dec; slides 6-8 Dec; rehearse with a timer at least twice by 9 Dec.
- In the slides, assign each slide a named speaker, time each half in rehearsal, and cross-brief each other on every kernel.

**Warning signs:** No GPU run by 30 Nov; Q1 not verified by 1 Dec; no plots by 6 Dec; rehearsal halves differ by more than 1 minute.

**Phase to address:** Phase 0/setup (environment + code inventory), final presentation phase (rehearsal).

## Technical Debt Patterns

| Shortcut | Immediate Benefit | Long-term Cost | When Acceptable |
|----------|-------------------|----------------|-----------------|
| Global-memory-only Q1 (no shared staging) | Faster to correct | Slower; weaker perf discussion | OK as first version; add shared staging if time remains |
| Fixed split | A_i | = | B_i | = d/2 in Q2a | Simpler indexing | Untested uneven splits | Acceptable if stated in slides and odd d handled |
| Bitonic sort for Q2b instead of merge-based sort | Easy, well known | Ignores merge-path reuse that the question implies | Avoid; build Q2b from repeated batched merges (width 1,2,4,…) |
| Skipping error checks | Less code | Silent failures in timings | Never |

## Integration Gotchas

| Integration | Common Mistake | Correct Approach |
|-------------|----------------|------------------|
| Colab/hosted notebook | Mixed GPU types across sessions; `%%writefile` stale files | Log GPU name in CSV; build from files in a git repo cloned into the session |
| nvcc arch flags | Default arch leads to JIT on first launch or "no kernel image" | `-arch=sm_<cc>` from `cudaGetDeviceProperties` |
| Koshik's existing code | Two divergent versions of Q1 | Inventory and merge on day 1 |

## Performance Traps

| Trap | Symptoms | Prevention | When It Breaks |
|------|----------|------------|----------------|
| Each thread binary-searches global memory (Q1/Q2a) | Low throughput | Stage A_i/B_i in shared memory first | All d; worst at large d |
| Shared-memory bank conflicts | Modest slowdown in shared-memory reads | Binary-search accesses are data-dependent so some conflicts are unavoidable; coalesced global→shared loads matter more. Don't over-optimize | Minor; mention, don't chase |
| Small d batching leaves most threads idle when tpb is small | Flat or poor throughput at small d | tpb = largest multiple of d ≤ 1024 | d < 32 |
| Q3 tile too small or large | Partition overhead or low occupancy | Sweep tileSize once (e.g. 256-2048 outputs per block) and pick | Large d |

## Security Mistakes

Not applicable (offline course project). The one relevant item: don't commit Colab/cluster credentials or tokens into the repo.

## UX Pitfalls (presentation as the "user")

| Pitfall | User Impact | Better Approach |
|---------|-------------|-----------------|
| Plots of raw time vs d without explanation | Grader can't see the insight | Add a throughput axis; annotate regime changes (e.g. occupancy, d > 32) |
| Code slides as screenshots of full kernels | Unreadable | Show the 10-15 key lines (index math, search loop) with highlights |
| Unlabeled GPU/conditions | Results not reproducible | One "setup" line: GPU, CUDA version, reps, N |

## "Looks Done But Isn't" Checklist

- [ ] **Q1:** verified on |A| = 0 / |B| = 0 / duplicates / sizes 1 and 1024, not just random balanced input
- [ ] **Q2a:** correct for N not a multiple of pairs-per-block and for numBlocks too small and too large; index explanation on a slide
- [ ] **Q2b:** output checked against std::sort per array; non-power-of-two d handled
- [ ] **Q3:** tile seams checked with duplicates; d at the largest size tested for correctness, not only timed
- [ ] **Timing:** warm-up done, events synchronized, kernel-only, ≥ 10 reps, GPU name recorded
- [ ] **compute-sanitizer** (memcheck + racecheck + synccheck) clean on a small run of each kernel
- [ ] **Presentation:** rehearsed with a timer; speaking split measured

## Recovery Strategies

| Pitfall | Recovery Cost | Recovery Steps |
|---------|---------------|----------------|
| Kernel hangs remotely | MEDIUM | Run the `__host__ __device__` search on the CPU with the failing input; add a loop-iteration cap with a printf in debug builds |
| Q3 not finished by ~6 Dec | MEDIUM | Ship the partition + global-memory merge version, verified, and present it honestly |
| GPU type changed mid-measurement | LOW | Rerun all timings in one session on one GPU (scripted sweep) |
| Uneven speaking time | LOW | Reassign slides at rehearsal |

## Pitfall-to-Phase Mapping

| Pitfall | Prevention Phase | Verification |
|---------|------------------|--------------|
| P10 environment / code inventory | Phase 0 (setup) | GPU hello + timing run logged; Koshik's code merged |
| P2, P9 harness and timing | Harness phase | Edge-case suite + timeKernel helper used by all kernels |
| P1, P3, P5, P6 | Q1 | Edge-case suite passes; sanitizer clean |
| P4, P5, P6 | Q2a / Q2b | N=1001, odd d, numBlocks sweep pass |
| P7, P8 | Q3 | Seam/duplicate tests; largest d correct |
| P10 speaking | Slides/rehearsal phase | Two timed rehearsals |

## Sources

- Proj2026.pdf §4, pp. 6-8 (Algorithm 1, Algorithm 2, Q1-Q3 statements): HIGH
- PROJECT.md (constraints, timeline, owners, hardware): HIGH
- Green, McColl & Bader, "GPU Merge Path", ICS 2012 (partition + merge stages, as cited by the subject): MEDIUM, not re-read this session
- NVIDIA CUDA C++ Programming Guide (`__syncthreads` in conditional code, shared memory limits) and Best Practices Guide (event timing, warm-up): MEDIUM, from training knowledge, not re-fetched

---
*Pitfalls research for: CUDA Merge Path course project (HPCA Project 4)*
*Researched: 2026-11-28*
