# Architecture Research

**Domain:** CUDA GPU Merge Path (single-block merge, batched merge/sort of small arrays, partitioned large merge)
**Researched:** 2026-11-28
**Confidence:** MEDIUM-HIGH. The algorithm structure is HIGH: it comes from the subject (Proj2026.pdf pp. 6-8, Algorithms 1-2, questions 1-3), which was read directly. The descriptions of Green et al. 2012 and Odeh et al. 2012 are MEDIUM: they come from my knowledge of the papers, and I did not re-fetch the papers in this session. Code sketches are UNVERIFIED until compiled on a GPU, because there is no nvcc on this machine.

## Standard Architecture

### System Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│ Host layer (C++)                                                      │
│  main_q*.cu: parse args (d, N, reps) → generate data → launch → check │
│  common/ : data gen (sorted / random), CPU refs, CUDA timer, CSV out  │
├──────────────────────────────────────────────────────────────────────┤
│ Kernel layer (__global__)                                             │
│  mergeSmall_k │ mergeSmallBatch_k │ sortSmallBatch_k │                │
│  partition_k (Q3 stage 1) │ mergeLarge_k (Q3 stage 2)                 │
├──────────────────────────────────────────────────────────────────────┤
│ Device helper layer (__device__ __forceinline__), shared by all       │
│  diagSearch(A,nA,B,nB,diag) → (ai,bi)   [Algorithm 2 binary search]   │
│  mergeOneElement / mergeRange (sequential merge of a short segment)   │
├──────────────────────────────────────────────────────────────────────┤
│ Memory: global (inputs, outputs, Q3 split points) ↔ shared (tiles)    │
└──────────────────────────────────────────────────────────────────────┘
         ↓ CSV (d, N, ms, GB/s)            ↓
   scripts/plot.py (matplotlib) → figures/*.png → slides
```

### Component Responsibilities

| Component | Responsibility | Implementation |
|-----------|----------------|----------------|
| `diagSearch` device helper | For diagonal k, find the point where the merge path crosses it (number of elements taken from A, k minus that from B). Use it in every kernel. | Binary search between the low point K and the high point P of the diagonal (Algorithm 2). Write it once, with the subject's (Qx = B index, Qy = A index) convention documented in a comment. |
| `mergeSmall_k` (Q1) | One block, n = \|A\|+\|B\| ≤ 1024 threads. Thread i writes M[i]. | Load A and B into shared memory, `__syncthreads()`, run Algorithm 2 for diagonal i, write M[i] to global memory. |
| `mergeSmallBatch_k` (Q2a) | Many pairs per block, with d threads per pair. | Qt = which pair within the block, tidx = diagonal within the pair, gbx = global pair id. Each group of d threads works on its own shared-memory slice at offset Qt*d. |
| `sortSmallBatch_k` (Q2b) | Sort each M_i of size d inside shared memory. | Bottom-up merge sort: run widths w = 1, 2, 4, ... < d. At each width, thread tidx finds which sub-pair it belongs to and merges its output element using `diagSearch`. Ping-pong between two shared buffers. Same Qt/tidx/gbx indexing as Q2a. |
| `partition_k` (Q3 stage 1) | Compute the merge-path split points at diagonals b*T, for b = 0..numBlocks, where T is the tile size. | One thread per diagonal (or thread 0 of each block) runs `diagSearch` on global A and B and writes the (aStart) value to a global `splits[]` array. |
| `mergeLarge_k` (Q3 stage 2) | Block b merges A[a_b..a_{b+1}) and B[k_b-a_b..k_{b+1}-a_{b+1}), which hold exactly T outputs. | Load the tile (≤ T elements of A plus B, combined size T) into shared memory, then run the Q1 algorithm locally (`diagSearch` per thread, or per thread-chunk), and write out coalesced. |
| CPU references | Algorithm 1 (sequential merge) and `std::sort`. | `common/cpu_ref.h`. Compare with memcmp or an element loop, and report the first mismatch index. |
| Timer | Times kernels only (no H2D/D2H), with warm-up and the median of R runs. | `cudaEvent` pair. Optionally adapt `Session1/TS3AddArrays1/timer.h`. |
| Error checking | Wrap every CUDA API call, and call `cudaGetLastError` plus a sync after each launch in debug builds. | `CUDA_CHECK` macro in `common/cuda_utils.h`. |
| Plotting | CSV → time vs d (log2 x-axis), plus throughput. | `scripts/plot.py`. |

## Recommended Project Structure

```
merge-path-project4/
├── common/
│   ├── cuda_utils.h      # CUDA_CHECK, launch-error check
│   ├── merge_path.cuh    # __device__ diagSearch + comments mapping to Algorithm 2
│   ├── cpu_ref.h         # Algorithm 1 sequential merge, batched refs, std::sort wrapper
│   ├── data_gen.h        # sorted random arrays, batch layout builders, seeded RNG
│   └── timer.h           # cudaEvent timer (warm-up + median of R)
├── src/
│   ├── q1_merge_small.cu         # mergeSmall_k + main (correctness sweep over |A|,|B|)
│   ├── q2a_merge_small_batch.cu  # mergeSmallBatch_k + main (sweep d, CSV)
│   ├── q2b_sort_small_batch.cu   # sortSmallBatch_k + main (sweep d, CSV)
│   └── q3_merge_large.cu         # partition_k + mergeLarge_k + main (sweep d, CSV)
├── scripts/plot.py
├── results/*.csv   figures/*.png
├── Makefile (nvcc -O3 -arch=sm_XX -std=c++17 -lineinfo)
└── README.md
```

### Structure Rationale

- **One `.cu` per question:** each question is graded and presented on its own (PROJECT.md key decision), and a single file per question is easy to put on a slide.
- **`merge_path.cuh` is the single source of the diagonal search.** Q1, Q2a, Q2b and Q3 all reuse it, so if it is fixed once, every question is fixed. Header-only `__forceinline__` avoids needing relocatable device code (`-rdc`).
- **Notebook execution:** the course labs run on hosted `.ipynb`. A small notebook that runs `!make && ./q2a ...` keeps this structure intact.

## Architectural Patterns

### Pattern 1: One diagonal search per output element (subject's Algorithm 2)

**What:** thread k handles diagonal Δk. If k > |A|, the search runs from K = (k−|A|, |A|) to P = (|A|, k−|A|); otherwise it runs from K = (0, k) to P = (k, 0). The thread binary-searches for the first point where A[Qy] > B[Qx−1] and A[Qy−1] ≤ B[Qx], then writes min(A[Qy], B[Qx]) to M[k].
**When:** Q1, Q2a, Q2b, and inside each Q3 tile. It fits sizes ≤ 1024, where each thread produces one output.
**Trade-offs:** every thread pays O(log n) searches. Green et al. instead have each thread search once and then sequentially merge a contiguous segment of length n/p. That is better when there are more outputs than threads (Q3 tiles larger than blockDim). Either way, implement Algorithm 2 first because it is what the subject grades.

```cuda
// Returns how many A elements precede output position `diag` (a), and
// b = diag - a. Equivalent to Algorithm 2's binary search on the
// A-index; simpler to verify than the (Qx,Qy) form. UNVERIFIED sketch.
__device__ __forceinline__ int diagSearch(const int* A, int nA,
                                          const int* B, int nB, int diag) {
  int lo = max(0, diag - nB), hi = min(diag, nA);
  while (lo < hi) {                       // find smallest a with A[a] > B[diag-a-1]
    int a = (lo + hi) >> 1;
    if (A[a] <= B[diag - a - 1]) lo = a + 1; else hi = a;
  }
  return lo;  // tie rule: A before B (A[i] <= B[j]) — must match the CPU ref for stability
}
```
Recommendation: keep a literal Algorithm 2 transcription for Q1 (graders will compare against it), and validate it against this compact form in tests.

### Pattern 2: Group-of-d indexing for batches (Q2a/Q2b)

**What:** `Qt = threadIdx.x / d` (which pair within the block), `tidx = threadIdx.x - Qt*d` (diagonal within the pair), `gbx = Qt + blockIdx.x*(blockDim.x/d)` (global pair index).
**Why the indices are needed (the answer for 2.a):** when d is small, one pair would give a block of only d threads. That under-fills the SM (blocks-per-SM limit, warps < 32 when d < 32), and N separate launches would be dominated by launch overhead. Packing blockDim.x/d pairs into one block fixes both. tidx stands in for threadIdx.x in the Q1 logic, Qt selects the shared-memory slice, and gbx selects the global data.
**Launch:** `threadsPerBlock = (1024/d)*d` (or 256/512 rounded to a multiple of d). Make it ≥ d and a multiple of d. When d does not divide 1024 some threads are lost, which is a plot talking point. Use a grid-stride loop over gbx (`for (g = gbx; g < N; g += gridDim.x*(blockDim.x/d))`) so an "arbitrary sufficiently big numBlocks" works for any N. Guard with `if (g < N)`, never with an early `return` before `__syncthreads()`.
**Trade-offs:** pairs inside the same warp diverge when d < 32. That is acceptable, and it is worth explaining in the slides.

### Pattern 3: Shared-memory ping-pong bottom-up sort (Q2b)

**What:** load M_i into `s0[Qt*d ...]`. For each width w = 1, 2, 4, ...: the thread with tidx is in sub-pair `p = tidx / (2w)` and has local diagonal `tidx - p*2w`. It runs `diagSearch` on src[p*2w .. +w) and src[p*2w+w .. +w), clipping the lengths at d, and writes `dst[tidx]`. Then `__syncthreads()` and swap the buffers. After log2(d) passes, write to global memory.
**Shared memory:** 2 × blockDim.x × 4 B ≤ 8 KB per block, which is no occupancy concern. The Q2a merge needs only 1 × blockDim.x ints (A_i|B_i lands contiguously, and M can go straight to global).
**Trade-offs:** every pass does O(log w) searches per element, giving O(d log² d) total work per array. A bitonic or odd-even network for the first passes would be faster, but it is out of scope. If d is not a power of 2, the last sub-pair is partial and must be clipped. Test d = 1000.

### Pattern 4: Two-stage partition + tile merge (Q3; Green et al. 2012, Odeh et al. 2012)

**What:** split the output M (size d = |A|+|B|) into tiles of T outputs (for example T = blockDim × items-per-thread). **Stage 1:** `partition_k` computes `aSplit[b] = diagSearch(A,nA,B,nB,b*T)` for b = 0..numTiles, with `aSplit[numTiles] = nA`, and stores it in global memory. **Stage 2:** block b reads aSplit[b] and aSplit[b+1], loads A[a0..a1) and B[b0..b1) (combined length ≤ T) into shared memory with coalesced loads, then runs Pattern 1 (or search-then-sequential-merge for items-per-thread > 1) on the tile, and writes M[b*T ..] coalesced.
**Why two kernels instead of one big `idx`-based kernel:** with a global `idx` (the subject's naive suggestion), every thread binary-searches the whole of A and B in global memory. That is O(log d) uncoalesced reads per output. Partitioning concentrates the global searches into one per tile. The merge stage then works on local, cached data. A separate partition kernel also gives a global sync point without cooperative groups. (Odeh et al. describe the same partition-then-merge idea in "Merge Path – Parallel Merging Made Simple"; Green et al. use cache-sized windows on GPU. Attribution is MEDIUM confidence; check the papers before quoting them in the slides.)
**Trade-offs:** a fused variant (each block searches its own two diagonals at the start) removes one launch and the `splits` buffer, and it is what ModernGPU/CUB do in effect. Keep two kernels anyway, because the subject explicitly asks for a partitioning stage and a merging stage. Time each stage separately for the slides.

## Data Flow

### Batch layout (Q2a/Q2b)

```
Q2a input  AB: [A_0 | B_0][A_1 | B_1] ... [A_{N-1} | B_{N-1}]   each pair d ints
           lenA: per-pair |A_i| (or a fixed |A_i| = d/2 recorded in the CSV)
Q2a output M:  [M_0][M_1]...                                     each d ints, M_i at i*d
Q2b input  M:  [M_0][M_1]...  unsorted, sorted in place or into a separate output
```
Pair g starts at `g*d`, so the global loads are fully coalesced: block slice = blockDim.x contiguous ints. Recommendation: store a `lenA[]` array, or fix |A_i| = d/2, and say which in the README. A random |A_i| tests the K/P branch of Algorithm 2 better. Use fixed d/2 for timing and random sizes for correctness.

### Key Data Flows

1. **Q1:** host sorted A, B → cudaMemcpy → `mergeSmall_k<<<1, nA+nB>>>` → shared A|B → per-thread search → M → host compare with Algorithm 1.
2. **Q2a/Q2b:** host builds N×d buffer → one launch, grid-stride over pairs → shared slice per group → M → host compare per pair (CPU ref loop).
3. **Q3:** A, B (d up to ~2^28) → `partition_k` → `aSplit[]` (global, numTiles+1 ints) → `mergeLarge_k` → M → host compare with `std::merge`. Timing columns: t_partition, t_merge, t_total, plus a `thrust::merge` baseline (baseline only).
4. **Measurement:** every main writes `results/qX.csv` (`d,N,threads,ms_median,ms_min,GBps`) → `plot.py`.

## Scaling Considerations

| Scale | Adjustment |
|-------|------------|
| d ≤ 1024 (Q1/Q2) | Everything lives in shared memory. Throughput depends on occupancy and how many pairs fit per block. |
| N large (≥1e5 pairs) | Grid-stride loop. The total buffer N×d×4 B must fit in device memory (N = 1e6, d = 1024 → 4 GB, which is too big for some GPUs; cap N·d). |
| d ≫ 1024 (Q3) | Tile size T of 1024-4096 with several items per thread. Partitions grow as d/T. Stays memory-bandwidth bound, so report GB/s against the device peak. |

### Scaling Priorities

1. **First bottleneck:** the global-memory binary search in a naive multi-block merge. Partitioning fixes it.
2. **Second bottleneck:** shared-memory bank conflicts and the log-factor of per-element searches inside a tile. Fix with items-per-thread plus a sequential merge (Green et al.).

## Anti-Patterns

### Anti-Pattern 1: `return` before `__syncthreads()` for out-of-range pairs
**What people do:** `if (gbx >= N) return;` and then a barrier later in the kernel.
**Why it's wrong:** undefined behaviour or a hang, because not every thread in the block reaches the barrier.
**Do this instead:** guard the loads and stores, and let every thread reach every barrier.

### Anti-Pattern 2: Inconsistent tie-breaking
**What people do:** one helper uses `<` and another uses `<=` for equal keys.
**Why it's wrong:** duplicates get lost or written twice, and the Q3 tile boundaries no longer agree with stage 1.
**Do this instead:** use one `diagSearch` with a documented rule (A wins ties), and test with heavy-duplicate inputs (keys in [0, 8)).

### Anti-Pattern 3: Timing including memcpy or the first launch
**Do this instead:** warm up, time the kernels only with events, take the median of ≥ 10 runs, and keep the same GPU for every run.

### Anti-Pattern 4: Q3 as "Q1 with idx = threadIdx.x + blockIdx.x*blockDim.x"
**Why it's wrong:** the subject itself calls this suboptimal. Use it only as a comparison baseline on the plot, if at all.

## Integration Points

### Internal Boundaries

| Boundary | Communication | Notes |
|----------|---------------|-------|
| kernels ↔ `merge_path.cuh` | inline device call | A single tie rule. Unit-test it through the Q1 kernel first. |
| host main ↔ `common/*` | header functions | The same CPU ref is used for verification by every question. |
| `partition_k` → `mergeLarge_k` | global `aSplit[]`, ordered by the stream | No host round-trip is needed between the stages. |
| mains → `plot.py` | CSV files | Fixed schema, so plots regenerate without edits. |

## Suggested Build Order

1. **common/** (CUDA_CHECK, data gen, CPU refs, timer) plus a trivial kernel to confirm the GPU environment works (notebook or lab machine).
2. **`diagSearch` + Q1 `mergeSmall_k`:** the literal Algorithm 2 transcription. Exhaustive correctness over all \|A\| in 0..n with n ≤ 1024, including empty A or empty B and duplicates.
3. **Q2a `mergeSmallBatch_k`:** reuse step 2 with the Qt/tidx/gbx indexing. Sweep d = 2..1024 (powers of 2, plus 1000) to produce the CSV and the plot.
4. **Q2b `sortSmallBatch_k`:** depends on step 3's indexing and step 2's search. Sweep d.
5. **Q3 `partition_k` + `mergeLarge_k`:** depends only on `diagSearch` and the tile logic from Q1, so it can be developed in parallel with steps 3-4 by the other partner once step 2 is green. Sweep d = 2^16..2^28.
6. **plot.py + README + slides.**

Steps 3/4 (P2 / P1) and step 5 (split between P1 and P2) can run in parallel once step 2 is done, which matches the owner split in PROJECT.md.

## Sources

- Proj2026.pdf, section 4, pp. 6-8 (Algorithms 1-2, questions 1-3, Qt/tidx/gbx indices). Read directly: HIGH.
- O. Green, R. McColl, D. A. Bader, "GPU Merge Path: A GPU Merging Algorithm", ICS 2012, doi:10.1145/2304576.2304621. Summarised from memory, not re-fetched: MEDIUM.
- S. Odeh, O. Green, Z. Mwassi, O. Shmueli, Y. Birk, "Merge Path – Parallel Merging Made Simple", IPDPSW 2012, doi:10.1109/IPDPSW.2012.202. From memory: MEDIUM.
- NVIDIA CUDA C++ Programming Guide (`__syncthreads` must be reached by every thread in the block; shared memory limits). From memory: MEDIUM-HIGH.
- ModernGPU / CUB merge design (fused partition, items-per-thread). From memory: LOW-MEDIUM, used only for the trade-off discussion.

---
*Architecture research for: CUDA Merge Path (HPCA Project 4)*
*Researched: 2026-11-28*
