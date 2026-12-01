# Phase 3: Q2a Batch Merge then Q2b Batch Sort - Research

**Researched:** 2026-12-01
**Domain:** CUDA batched merge-path (many small merges / many small sorts, one launch each, shared memory)
**Confidence:** HIGH on algorithm/indexing (derived from assignment text + the existing `merge_path.cuh`), MEDIUM on performance-curve predictions (no GPU run yet)

No CONTEXT.md exists for this phase. Locked decisions below come from STATE.md and the orchestrator brief.

<user_constraints>
## User Constraints (from STATE.md / orchestrator brief; no CONTEXT.md)

### Locked Decisions
- Tie rule: A wins equal keys everywhere; std::merge is the oracle.
- tpb = (1024/d)*d, so 1024 when d = 1024.
- Q2b = bottom-up merge sort via repeated batched merge-path passes inside one block, in shared memory.
- No local GPU: GPU runs are human checkpoints.
- Phase 3 runs in parallel with Phase 4 (Q3); code freeze ~6 Dec.
- Owners: Q2a Alejandro (primary), Q2b Koshik (primary); each reviews the other.

### Claude's Discretion
- |A_i| vs |B_i| split policy (assignment does not fix it), N for the timing sweep, grid-stride vs guard, file layout, test structure.

### Deferred Ideas (OUT OF SCOPE)
- Thrust/CUB baselines (Phase 5, PRES-03), plots (Phase 5), bitonic/odd-even first passes, generic key types, sorting one big array.
</user_constraints>

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| BM-01 | `mergeSmallBatch_k`, N>=1000, Qt/tidx/gbx, tpb=(1024/d)*d, any numBlocks, N not multiple of pairs/block | Pattern 1 kernel, grid-stride loop, unconditional barriers |
| BM-02 | Written explanation of why Qt, tidx, gbx | "Why the indices" section (slide-ready text) |
| BM-03 | Time vs d at fixed N incl. non-powers of two, explained | Timing protocol + curve predictions |
| BS-01 | `sortSmallBatch_k`, bottom-up, matches std::sort, non-pow2 d | Pattern 2 kernel with clipping rule |
| BS-02 | Time vs d measured and explained | Timing protocol + curve predictions |
</phase_requirements>

## Summary

The assignment (Proj2026.pdf p.7, read directly) says: N >= 1e3 arrays A_i, B_i with |A_i|+|B_i| = d <= 1024; launch `mergeSmallBatch_k<<<numBlocks, threadsPerBlock>>>` with threadsPerBlock a multiple of d and "smaller than 1024", numBlocks "arbitrary sufficiently big"; the student must "figure out why" `Qt = threadIdx.x/d`, `tidx = threadIdx.x - Qt*d`, `gbx = Qt + blockIdx.x*(blockDim.x/d)` matter. **The split of d between |A_i| and |B_i| is NOT specified** (only the sum is d), and Q2b only says "sort many arrays M_i of size d <= 1024". [VERIFIED: Proj2026.pdf, pdftotext of section 4]

The existing `common/merge_path.cuh` already provides `diag_search` and `merge_path_element(A,nA,B,nB,k)` (A wins ties, `size_t` args, host+device). Q2a is then: load one pair's d contiguous ints into a shared slice, call `merge_path_element` with `k = tidx`, write to global at `gbx*d + tidx`. Q2b is: load M_i into shared memory, then for w = 1,2,4,... < d run one round where thread `tidx` computes output element `tidx` of the merge of the two width-w runs containing it, ping-ponging between two shared buffers with a `__syncthreads()` per round; clip the last run at d for non-power-of-two d. Both kernels need only `merge_path_element`; no new search code.

The biggest planning lever: `merge_path.cuh` is plain C++ off-GPU, so the **index arithmetic and the per-round clipping can be written as small `MP_HD` helper functions and unit-tested on any CPU with g++** (mirroring `tests/test_merge_path_cpu.cpp`) before the human GPU checkpoint. Neither g++ nor nvcc exists on this Windows machine (probed: both missing), so even the CPU test must run on the GPU host or WSL; plan that as the first checkpoint.

**Primary recommendation:** Put both kernels' per-element logic in `common/batch_merge.cuh` (MP_HD helpers: `merge_batch_element`, `sort_round_element`), test them serially on CPU against `std::merge` / `std::sort`, then wrap them in thin `__global__` kernels with a grid-stride loop and unconditional barriers; one `.cu` driver per question that checks PASS first, then times.

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Pair/array to thread-group mapping (Qt, tidx, gbx) | Device kernel | Host (picks tpb, numBlocks) | Mapping is in-kernel; host only guarantees tpb multiple of d |
| Diagonal search / merge element | Device helper (`merge_path.cuh`) | Host (CPU emulation test) | Single shared source, compiled both ways |
| Staging pairs/arrays | Shared memory | Global memory (coalesced load/store) | d <= 1024 ints per pair fit; avoids per-thread global binary searches |
| Batch data generation, oracle, PASS/FAIL | Host (`data_gen.h`, `cpu_ref.h`, `check.h`) | - | Already exist; `cpu_sort_batch` already exists for Q2b |
| Timing / CSV | Host (`time_kernel_ms`) | - | Existing event-based median timer |

## Standard Stack

Nothing new is installed. Reuse what Phase 2 builds. No external packages are recommended, so no Package Legitimacy Audit applies (Thrust/CUB baselines belong to Phase 5).

| Component | Source | Purpose |
|-----------|--------|---------|
| `diag_search`, `merge_path_element` | `common/merge_path.cuh` [VERIFIED: read] | The only search; A wins ties |
| `random_ints`, `random_sorted` | `common/data_gen.h` [VERIFIED: read] | Generate A_i/B_i (sorted) and M_i (unsorted) |
| `cpu_merge`, `cpu_sort_batch(M, d)` | `common/cpu_ref.h` [VERIFIED: read] | Oracles. `cpu_sort_batch` sorts each d-block |
| `check_equal` | `common/check.h` [VERIFIED: read] | PASS/FAIL with first mismatch index |
| `CUDA_CHECK`, `CUDA_CHECK_LAUNCH`, `time_kernel_ms(launch, reps=20)`, `print_device_info` | `common/cuda_utils.h` [VERIFIED: read] | Error checks, median event timing |

Compile: Phase 1 fixes the flags: `nvcc -O3 -std=c++17 -lineinfo -arch=sm_XX`. Correctness runs may use `-G -O0` under compute-sanitizer; never time `-G`. [CITED: .planning/research/STACK.md]

Gap to flag: `check_equal` only reports the first mismatch as a flat index. For batches, the driver should also print `pair = idx / d, pos = idx % d` (small helper in the driver, not a new header).

## Architecture Patterns

### Data flow

```
host: random sorted A_i,B_i (or random M_i) ──► flat buffers, stride d
        │  cudaMemcpy H2D (outside timing)
        ▼
launch <<<numBlocks, tpb = (1024/d)*d>>>   ppb = tpb/d pairs per block
  block b, thread t:  Qt = t/d ; tidx = t - Qt*d ; gbx = Qt + b*ppb
  for (g0 = b*ppb ; g0 < N ; g0 += gridDim.x*ppb)    <- block-uniform trip count
      gbx = g0 + Qt ; active = (gbx < N)
      active: s[Qt*d + tidx] = in[gbx*d + tidx]       (coalesced)
      __syncthreads()                                  (unconditional)
      Q2a: active: out[gbx*d+tidx] = merge_path_element(sA, nA, sB, d-nA, tidx)
      Q2b: log2(d) rounds, ping-pong s0/s1, __syncthreads() each round
      __syncthreads()                                  (before next slice overwrite)
        ▼
D2H ──► check_equal vs cpu_merge / cpu_sort_batch ──► CSV row
```

### Recommended structure
```
common/batch_merge.cuh        # MP_HD helpers (CPU-testable) + tpb/ppb helpers
q2a/q2a_merge_small_batch.cu  # mergeSmallBatch_k + main (verify then sweep)
q2b/q2b_sort_small_batch.cu   # sortSmallBatch_k + main
tests/test_batch_cpu.cpp      # g++ test: serial emulation of both kernels
results/q2a.csv, q2b.csv      # one row per (d, N, tpb, numBlocks, rep? or median)
```
(Match whatever directory convention Phase 2 chose for Q1; the point is helper header + thin kernel + driver.)

### Pattern 1: Q2a `mergeSmallBatch_k`

**Split policy (recommended, Claude's discretion):** contiguous layout per pair `[A_i | B_i]`, d ints at `in[i*d]`, with a per-pair `const int* lenA` array (`nA = lenA[gbx]`). Tests use (a) fixed `nA = d/2` (and `d/2` floor for odd d), (b) random `nA` in [0,d] including 0 and d. The kernel never needs to know which; this covers both readings of the assignment, costs one extra int read per pair, and keeps `merge_path_element` identical to Q1. Time the fixed d/2 split for the sweep (state this in the CSV/README). `[ASSUMED]` that the grader accepts any split since the PDF only fixes |A_i|+|B_i| = d.

```cpp
// Source: derived from Proj2026.pdf p.7 + common/merge_path.cuh (read). UNCOMPILED: verify on GPU host.
__global__ void mergeSmallBatch_k(const int* __restrict__ AB, const int* __restrict__ lenA,
                                  int* __restrict__ M, int N, int d)
{
    __shared__ int s[1024];                       // tpb <= 1024 ints: ppb slices of d
    const int ppb  = blockDim.x / d;              // pairs per block (tpb is a multiple of d)
    const int Qt   = threadIdx.x / d;             // slot of my pair inside this block
    const int tidx = threadIdx.x - Qt * d;        // my diagonal inside my pair
    for (long long g0 = (long long)blockIdx.x * ppb; g0 < N; g0 += (long long)gridDim.x * ppb) {
        const long long gbx = g0 + Qt;            // global pair index
        const bool active = gbx < N;
        if (active) s[Qt * d + tidx] = AB[(size_t)gbx * d + tidx];
        __syncthreads();                          // all of the slice loaded
        if (active) {
            int nA = lenA ? lenA[gbx] : d / 2;
            const int* A = s + Qt * d;            // A_i then B_i are adjacent in the slice
            M[(size_t)gbx * d + tidx] = merge_path_element(A, nA, A + nA, d - nA, tidx);
        }
        __syncthreads();                          // slice free before next iteration reloads it
    }
}
```
The loop trip count depends only on blockIdx/gridDim/N, so it is uniform within a block and the barriers are legal. Never `return` early for `gbx >= N`.

**numBlocks cases (success criterion 1):** too small = 1 (or 7); exact = `ceil(N/ppb)`; too large = `3*ceil(N/ppb)` and `65535`-ish (grid x limit is 2^31-1 on CC >= 3.0, so large is fine). For d = 1024, ppb = 1, so "too small" means 1 block loops over 1001 pairs.

**Interpretation note:** PDF says threadsPerBlock "smaller than 1024"; with d = 1024 the only multiple is 1024 (hardware max, legal). Record this one-liner in README. [CITED: PITFALLS.md Pitfall 4; PDF p.7]

### Why the indices are needed (BM-02, slide-ready text)

- **Problem:** one pair has only d threads (d = 2 gives a 2-thread block: 1/16 of a warp, tiny blocks hit the resident-blocks-per-SM cap, and N launches or N tiny blocks waste the GPU). Packing `ppb = tpb/d` pairs into one 1024-thread block fills warps and the SM.
- **`Qt = threadIdx.x / d`:** which of the block's `ppb` pairs this thread serves; selects the thread's private shared-memory slice `s[Qt*d ...]`, so pairs in one block never read each other's data.
- **`tidx = threadIdx.x - Qt*d` (= `threadIdx.x % d`):** the thread's diagonal *inside its own pair*; it replaces `threadIdx.x` of Q1 so the Algorithm-2 search sees indices 0..d-1 per pair, not 0..tpb-1.
- **`gbx = Qt + blockIdx.x*(blockDim.x/d)`:** the pair's global id; it selects which A_i/B_i to load from global memory and where to write M_i (`gbx*d + tidx`), and is compared with N for the tail guard. Without `blockDim.x/d` (not `blockDim.x`) blocks would overlap pair ids.
- **Why tpb must be a multiple of d:** otherwise the last `tpb % d` threads belong to a partial pair (wrong Qt, spill into a neighbour). `(1024/d)*d` leaves `1024 - ppb*d` threads unused for non-divisor d.
- **Needed for correctness too:** the barrier discipline (guard with `active`, not `return`) is what makes the tail pairs and extra blocks safe.

### Pattern 2: Q2b `sortSmallBatch_k` (course-intended approach)

The assignment gives no Q2b hint beyond "sorts many arrays"; the course-intended route (Q1's merge path reused for bottom-up sort) is the project's locked decision. Per round with run width w (w = 1, 2, 4, ... while w < d): thread `tidx` produces output position `tidx` of the merge of the two adjacent runs that contain it.

```
base = (tidx / (2*w)) * 2*w          // start of my 2w-block   (base < d since tidx < d)
k    = tidx - base                   // local diagonal
nA   = min(w, d - base)              // >= 1
nB   = min(w, d - base - nA)         // >= 0; 0 for a trailing lone run
dst[tidx] = merge_path_element(src+base, nA, src+base+nA, nB, k)
```
Clipping rule is the whole non-power-of-two story: a trailing run shorter than w is merged with an empty B (nB = 0), which `merge_path_element` handles (diag_search returns k; `b >= nB` takes A). I traced this against `merge_path.cuh`: with nB = 0, `lo = k`, `hi = min(k, nA) = k`, loop skipped, reads A[k] with k < nA. Example d = 5: w=1 blocks [0,2) [2,4) [4]; w=2 blocks [0,4) and [4] with nB=0; w=4 base=0 nA=4 nB=1. After the loop `w >= d`, sorted.

```cpp
// Source: derived; UNCOMPILED. Helper is MP_HD so tests/test_batch_cpu.cpp can call it serially.
template <typename T>
MP_HD T sort_round_element(const T* src, int d, int w, int tidx) {
    int base = (tidx / (2 * w)) * 2 * w;
    int nA = min(w, d - base);               // use std::min on host via MP_HD wrapper macro
    int nB = min(w, d - base - nA);
    return merge_path_element(src + base, (size_t)nA, src + base + nA, (size_t)nB, (size_t)(tidx - base));
}

__global__ void sortSmallBatch_k(const int* __restrict__ in, int* __restrict__ out, int N, int d)
{
    __shared__ int buf[2][1024];
    const int ppb = blockDim.x / d, Qt = threadIdx.x / d, tidx = threadIdx.x - Qt * d;
    for (long long g0 = (long long)blockIdx.x * ppb; g0 < N; g0 += (long long)gridDim.x * ppb) {
        long long gbx = g0 + Qt; bool active = gbx < N;
        int* cur = buf[0] + Qt * d; int* nxt = buf[1] + Qt * d;   // per-pair slices in each buffer
        if (active) cur[tidx] = in[(size_t)gbx * d + tidx];
        __syncthreads();
        for (int w = 1; w < d; w *= 2) {                // uniform across the whole block (same d)
            if (active) nxt[tidx] = sort_round_element(cur, d, w, tidx);
            __syncthreads();
            int* t = cur; cur = nxt; nxt = t;           // swap: same on every thread, per-slice pointers
        }
        if (active) out[(size_t)gbx * d + tidx] = cur[tidx];
        __syncthreads();                                // before next grid-stride reload
    }
}
```
`cur`/`nxt` swap is thread-local pointer state, but because every thread runs the same number of rounds it stays consistent across the block. Output to a separate `out` buffer keeps the input intact for re-timing (in-place would make repeated timed launches sort already-sorted data and flatter the numbers, though merge sort here is data-oblivious in work; still prefer out-of-place).

Shared memory: 2*1024*4 = 8 KB static, under the 48 KB default. [CITED: PITFALLS.md Pitfall 6/7 sizing note]

**Cost model for the explanation:** rounds = ceil(log2 d); each round does one binary search of length ~log2(w)+1 per thread, so per-array work is O(d * log d * log d) in the worst case (sum over rounds of log w = O(log^2 d)); barriers = log2(d) per tile iteration. Time at fixed N therefore grows super-linearly in d: ns/element rises roughly with log^2 d. `[ASSUMED]` until measured.

### Anti-Patterns to Avoid
- **`if (gbx >= N) return;` before `__syncthreads()`:** undefined behavior; use `active`. [CITED: PITFALLS.md Pitfall 5]
- **In-place round without ping-pong:** thread t writes a slot another thread still reads. Always two buffers. racecheck catches this.
- **`gbx*d` in `int`:** with N = 16384, d = 1024 it is 16.7M, fine, but cast to `size_t` anyway (cheap, and N is user-tunable). `[CITED: PITFALLS.md Pitfall 8]`
- **Deriving `ppb` from `gridDim`/`N`:** it is `blockDim.x/d` only.
- **Different tie rule in kernel vs oracle:** for int keys output values are identical either way, but tile/round consistency still needs one rule; use `merge_path_element` only. Note the PDF's own Algorithm 1 puts B first on ties (`A[i] < B[j]` strict), the opposite of the project decision; harmless for plain ints (equal keys indistinguishable) but do not mix `diag_search` and a hand-rolled `<` search. [VERIFIED: PDF Algorithm 1 text]

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Diagonal search | A second copy in Q2 files | `merge_path_element` / `diag_search` | MP-01: single source, already tested on CPU |
| Sorted pair generation | Custom generator | `random_sorted` ×2 per pair | Exists, seeded |
| Batch sort oracle | Custom loop | `cpu_sort_batch(M, d)` | Exists |
| Median timing | Own event code | `time_kernel_ms(launch, reps)` | Exists |
| Sorting network for first rounds | Bitonic/odd-even in Q2b | Merge rounds from w = 1 | Out of scope; merge-path reuse is the point |

## Common Pitfalls

### Pitfall 1: Barrier inside divergent control flow
**What goes wrong:** hang/garbage when the last block has inactive groups. **How to avoid:** `active` predicate, barriers at loop-body top level, trip counts block-uniform. **Warning sign:** results fine for N divisible by ppb, wrong/hang for N = 1001.

### Pitfall 2: tpb not a multiple of d / ppb = 0
**What goes wrong:** d > 1024 or tpb computed as `min(1024, ...)`. **How to avoid:** host helper `tpb = (1024/d)*d`, `assert(d>=1 && d<=1024 && tpb % d == 0)`. For d = 1000, tpb = 1000 (24 slots idle); for d = 513..1023, ppb = 1.

### Pitfall 3: Non-power-of-two clipping in Q2b
**What goes wrong:** reading past `d` into the next pair's slice in shared memory (silent: it is still in-bounds of `buf`, so memcheck may not flag it, only wrong output). **How to avoid:** the `min` clipping above; test d in {3, 5, 100, 513, 1000}; the CPU emulation must compare against `std::sort`. Note sanitizer memcheck on shared memory only catches out-of-block-allocation accesses, so correctness needs the oracle, not the sanitizer alone. `[ASSUMED]` memcheck granularity for static shared arrays.

### Pitfall 4: Grid-stride loop with a stale barrier
**What goes wrong:** second iteration's loads overwrite a slice before slower threads finished reading it. **How to avoid:** trailing `__syncthreads()` at the end of each iteration (kept in the sketches above).

### Pitfall 5: Misleading timing
Fixed N means total work grows with d; also report ns/element (`ms*1e6/(N*d)`). Exclude H2D/D2H, warm-up first (already in `time_kernel_ms`). Use `numBlocks = ceil(N/ppb)` for the timing sweep (no grid-stride re-entry); a separate small experiment can vary numBlocks. Never time `-G`. Time Q2a with the fixed d/2 split and note it.

### Pitfall 6: Occupancy sawtooth is easy to over-claim
For d where `ppb*d < 1024` (e.g. 600 -> tpb 600, 1000 -> 1000, 700 -> 700) fewer threads per block and a different blocks-per-SM count appear. Explain with the actual GPU's limits (max threads/SM, max blocks/SM) from `cudaGetDeviceProperties`, printed in the CSV header; do not quote limits from memory. [`[ASSUMED]`: typical 2048 threads/SM on CC 8.0, 1536 on 8.6/8.9, 1024 on 7.5; verify per host.]

## Code Examples

CPU-side serial emulation (testable without a GPU; same pattern as `tests/test_merge_path_cpu.cpp`):

```cpp
// Source: pattern of existing tests/test_merge_path_cpu.cpp (read). UNCOMPILED.
// Emulate the Q2a grid: loop blockIdx, threadIdx serially; assert each (gbx,tidx) is written exactly once.
for (int b = 0; b < numBlocks; ++b)
  for (int t = 0; t < tpb; ++t) {
    int ppb = tpb / d, Qt = t / d, tidx = t - Qt*d;
    for (long long g0 = (long long)b*ppb; g0 < N; g0 += (long long)numBlocks*ppb) {
      long long gbx = g0 + Qt; if (gbx >= N) continue;
      const int* A = &AB[gbx*d]; int nA = lenA[gbx];
      out[gbx*d + tidx] = merge_path_element(A, nA, A+nA, d-nA, tidx);
      ++writes[gbx*d + tidx];
    }
  }
// then: out == per-pair cpu_merge, and every writes[] == 1 (catches skipped/double-covered pairs)
```
Q2b emulation: per array run `for w: for tidx: nxt[tidx] = sort_round_element(cur,d,w,tidx); swap` and compare with `std::sort`. This checks all clipping logic for every d in 1..1024 in seconds. (CPU test cannot catch races/barrier bugs; that is racecheck's job on the GPU.)

CSV row (extends STACK.md schema): `question,d,N,tpb,numBlocks,ppb,split,ms_median,ns_per_elem,gpu,sm,nvcc,seed`.

Sweep lists: d = {2,4,8,16,32,64,128,256,512,1024} plus non-powers {3,5,6,7,12,24,48,96,100,200,300,500,513,600,700,1000,1023}; N = 16384 (keeps d=1024 buffers at 64 MB per array; adjust if the GPU is small). Correctness list: N = 1001 with d in {1?,2,3,100,1000,1024} (success criterion) plus edge pairs: nA = 0, nA = d, all-equal keys, keys 0..3, d = 1 (Q2b: copy only; Q2a: d=1 means nA in {0,1}).

## State of the Art

| Old / naive | Current | Impact |
|-------------|---------|--------|
| One block per pair | Several pairs per block via Qt/gbx | Fills warps/SMs at small d |
| Per-thread global binary search | Stage in shared, search in shared | Coalesced load, fast search |
| Sort via repeated passes over global memory | All rounds inside one block in shared memory | One global read and one write per element |
| Library baseline | `cub::DeviceSegmentedSort`, `thrust` | Phase 5 baseline only, not this phase |

## Assumptions Log

| # | Claim | Section | Risk if Wrong |
|---|-------|---------|---------------|
| A1 | Any |A_i|/|B_i| split is acceptable since the PDF only fixes the sum | Pattern 1 | Grader expects d/2 or a specific split; lenA-based kernel covers both, low risk |
| A2 | Q2b cost ~ O(d log^2 d) per array and ns/elem rises ~log^2 d | Pattern 2 | Curve explanation must be adjusted to measurements |
| A3 | Per-SM thread/block limits (2048/1536/1024) | Pitfall 6 | Sawtooth explanation; read device props instead |
| A4 | memcheck does not catch intra-block-allocation shared overreads | Pitfall 3 | None if oracle compare is always run |
| A5 | PDF's "smaller than 1024" allows tpb = 1024 for d = 1024 | Pattern 1 | Would need ppb handling d=1024 differently; unavoidable otherwise |

## Open Questions

1. **GPU host / `-arch`** is a Phase 1 output; Phase 3 cannot be compiled until it exists. Recommendation: plan the first task as "compile + run CPU emulation tests on the GPU host (or any g++)".
2. **Does Phase 2 fix the directory layout and `Makefile` targets?** Plan should follow whatever Phase 2 produced; adopt `common/batch_merge.cuh` only if Q1 did not already create an equivalent.
3. **Dynamic vs static shared memory:** static 4 KB / 8 KB is enough (tpb <= 1024); no opt-in needed. Revisit only if tpb limits change.

## Environment Availability

| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| nvcc / CUDA GPU | All GPU runs | No (this machine) | - | Human checkpoint on GPU host |
| g++ | CPU emulation tests | No on this machine (probed) | - | Run on GPU host / WSL |
| pdftotext (poppler) | Reading PDFs | Yes | - | - |
| Python 3 | plots (Phase 5) | `which python3` failed in bash; `python` exists (Python313 on PATH) | - | Not needed in Phase 3 |

Missing with no fallback: none blocking, but all verification is deferred to the GPU/g++ host.

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | Plain C++/CUDA executables printing PASS/FAIL via `check_equal` (project convention; no gtest) |
| Config file | none; `Makefile` targets from Phase 1/2 |
| Quick run command | `g++ -O2 -std=c++17 -I common tests/test_batch_cpu.cpp -o test_batch_cpu && ./test_batch_cpu` |
| Full suite command | `make q2a q2b && ./q2a --verify && ./q2b --verify && compute-sanitizer --tool memcheck ./q2a --verify && compute-sanitizer --tool racecheck ./q2a --verify` (same for q2b) |

### Phase Requirements to Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| BM-01 | Emulated grid covers each (pair, diag) exactly once, matches `std::merge`, for N=1001, d in {2,3,100,1000,1024}, numBlocks small/exact/large, nA edge cases | CPU unit | `./test_batch_cpu` | Wave 0 |
| BM-01 | Real kernel PASS for same matrix | GPU integration (human checkpoint) | `./q2a --verify` | Wave 0 |
| BM-02 | Index-explanation text in README with diagram | manual (review by partner) | grep README for Qt/tidx/gbx | Wave 0 |
| BM-03 | CSV has rows for d = 2..1024 + non-powers at fixed N, median of >=10 reps | GPU run | `./q2a --sweep > results/q2a.csv` ; `wc -l`, check columns | Wave 0 |
| BS-01 | Emulated rounds equal `std::sort` for every d in 1..1024 | CPU unit | `./test_batch_cpu` | Wave 0 |
| BS-01 | Kernel equals `cpu_sort_batch` for all arrays; sanitizer clean | GPU + sanitizer | `./q2b --verify`; `compute-sanitizer` memcheck+racecheck | Wave 0 |
| BS-02 | CSV rows + curve paragraph | GPU run + doc | `./q2b --sweep` | Wave 0 |

### Sampling Rate
- **Per task commit:** CPU emulation test (seconds, no GPU).
- **Per wave merge:** build both questions; GPU `--verify` at the next checkpoint.
- **Phase gate:** all GPU verify runs PASS and sanitizer logs clean (pasted), CSVs present, README paragraphs reviewed by the partner.

### Wave 0 Gaps
- [ ] `tests/test_batch_cpu.cpp` (BM-01, BS-01 logic, runnable without GPU)
- [ ] `common/batch_merge.cuh` (MP_HD helpers) and both drivers with `--verify` / `--sweep` modes
- [ ] A `lenA` generator in the driver (fixed d/2 and random splits)
- [ ] Human checkpoints: (1) GPU PASS + sanitizer logs, (2) sweep CSV on the final GPU

## Security Domain

Local-only research kernels, no network, no user data, no auth. ASVS categories V2/V3/V4/V6 do not apply. V5 (input validation) applies only as host-side asserts (`1 <= d <= 1024`, `tpb % d == 0`, `N >= 1`, `size_t` offsets). Memory-safety class threats (OOB shared/global access from bad clipping) are mitigated by the CPU oracle plus `compute-sanitizer` memcheck/racecheck. `security_enforcement` not set in config; nothing further needed.

## Sources

### Primary (HIGH)
- `C:\Users\cuqui\HPCA\Proj2026.pdf` section 4 (Q2a/Q2b text, Qt/tidx/gbx definitions, Algorithms 1-2), read via pdftotext.
- `common/merge_path.cuh`, `cpu_ref.h`, `data_gen.h`, `check.h`, `cuda_utils.h`, `tests/test_merge_path_cpu.cpp` (read directly).
- `.planning/research/ARCHITECTURE.md`, `PITFALLS.md`, `FEATURES.md`, `STACK.md` (read; sketches there are unverified).
- Course TS12/TS13 PDFs (batch dot product, batch small-matrix multiply): same one-launch / group-of-threads-per-problem pattern, regime split by problem size; confirms the course style, no merge code.

### Secondary / Tertiary
- Hardware per-SM limits and performance-curve predictions: training knowledge, `[ASSUMED]`; confirm with device properties and measurements.
- No GPU compile was possible; all kernel code in this document is uncompiled.

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH (existing files read)
- Architecture/indexing: HIGH (assignment text + traced edge cases through `merge_path.cuh`)
- Pitfalls: HIGH for barriers/clipping, MEDIUM for occupancy and curve shape
- Performance explanations: MEDIUM, must be confirmed against measured CSV

**Research date:** 2026-12-01
**Valid until:** 2026-12-09 (project deadline)
