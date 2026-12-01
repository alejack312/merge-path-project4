# Requirements: Merge Big and Batch Sort Small (HPCA Project 4)

**Defined:** 2026-11-28
**Core Value:** Every kernel produces output identical to a CPU reference merge/sort, and its execution time vs d is measured and explained in the slides.

## v1 Requirements

### Environment

- [ ] **ENV-01**: A team member can compile and run a CUDA program on the chosen GPU host. The GPU name, compute capability and nvcc version are recorded in the README.
- [ ] **ENV-02**: Any code Koshik has already written is inventoried and either merged into this repo or explicitly discarded.
- [ ] **ENV-03**: `make` (or one documented `nvcc` command per question) builds every question with `-O3 -std=c++17 -lineinfo -arch=sm_XX` for the target GPU.

### Harness

- [ ] **HARN-01**: A shared `common/` provides a `CUDA_CHECK` macro, seeded random sorted-array generation, and CPU references (`std::merge`, `std::sort`).
- [ ] **HARN-02**: Every kernel's output is compared exactly against the CPU reference. A run reports PASS/FAIL with the first mismatching index.
- [ ] **HARN-03**: The edge-case suite covers |A|=0, |B|=0, all A < all B and the reverse, all keys equal, keys drawn from 0..3, sizes {1, 31, 32, 33, 511, 512, 1023, 1024}, and uneven splits.
- [ ] **HARN-04**: Kernels are timed with CUDA events: a warm-up launch, at least 10 repetitions, the median reported, and host↔device copies excluded. Results are appended to CSV with the GPU name.
- [ ] **HARN-05**: Each kernel runs clean under `compute-sanitizer` (memcheck and racecheck) at least once.

### Merge Path (Q1)

- [ ] **MP-01**: A single `__host__ __device__` diagonal search in `merge_path.cuh` implements Algorithm 2 with one tie rule (A wins on equal keys). Every question uses it.
- [ ] **MP-02**: `mergeSmall_k` merges sorted A and B with |A|+|B| ≤ 1024 using one block, one thread per diagonal, and passes HARN-02/03 for every size in 1..1024.

### Batch Merge (Q2a)

- [ ] **BM-01**: `mergeSmallBatch_k` merges N ≥ 1000 pairs (A_i, B_i) with |A_i|+|B_i| = d ≤ 1024 in one launch, using Qt/tidx/gbx, with threadsPerBlock = (1024/d)·d. It is correct for any numBlocks (grid-stride or guarded) and for N that is not a multiple of the pairs per block.
- [ ] **BM-02**: A written explanation (README and slide) of why Qt, tidx and gbx are needed.
- [ ] **BM-03**: Execution time is measured for d = 2, 4, …, 1024 (plus non-powers of two) at fixed N, and the curve's shape is explained.

### Batch Sort (Q2b)

- [ ] **BS-01**: `sortSmallBatch_k` sorts N arrays of size d ≤ 1024 by bottom-up merge sort in shared memory (log2(d) rounds reusing the diagonal search). Output matches `std::sort` for every array, including non-power-of-two d.
- [ ] **BS-02**: Execution time vs d is measured and explained.

### Large Merge (Q3)

- [ ] **LM-01**: A partition kernel computes each block's start indices in A and B by diagonal search and writes them to global memory. A merge kernel then merges each block's tile in shared memory. Output is correct across tile boundaries and with duplicate keys.
- [ ] **LM-02**: 64-bit offsets throughout. Tested up to the largest d that fits in device memory.
- [ ] **LM-03**: Execution time vs d (from 2^16 up to the largest feasible d) is measured, with the partition and merge stages timed separately. The curve is explained, including against the naive single-index version.

### Analysis & Presentation

- [ ] **PRES-01**: `scripts/plot.py` produces the time-vs-d figures for Q2a, Q2b and Q3 from the CSV.
- [ ] **PRES-02**: Effective bandwidth (GB/s) is reported and compared with the measured device-to-device memcpy bandwidth.
- [ ] **PRES-03**: Thrust/CUB timings appear as labelled baselines only (thrust::merge for Q3, CUB segmented sort for Q2b).
- [ ] **PRES-04**: 5–6 results slides plus code-explanation slides. Each slide has a named speaker and the speaking split is even.
- [ ] **PRES-05**: Two timed rehearsals fit in 8–10 minutes without questions. Each partner can answer questions on the other's kernels.
- [ ] **PRES-06**: The README covers requirements, build, run, how to read the outputs, and the GPU used. Code is commented throughout.
- [ ] **PRES-07**: Slides (PDF) and a source archive are emailed to L. Abbas Turki by 9 Dec 2026.

## v2 Requirements

Deferred: only if the time allows after the v1 code freeze.

- **EXT-01**: Shared-memory vs global-memory variant of Q1, with timings compared
- **EXT-02**: Items-per-thread sweep for the Q3 merge kernel
- **EXT-03**: Bank-conflict profiling (Nsight Compute)

## Out of Scope

| Feature | Reason |
|---------|--------|
| Projects 1, 2, 3, 5 and 6 | The team is assigned Project 4 only |
| Thrust/CUB inside graded kernels | The subject asks us to write the kernels |
| Generic key types and key-value pairs | Not asked; adds templating risk |
| Multi-GPU, or sorting one large array | Not asked |
| Full roofline model | Not worth it in 11 days; GB/s vs memcpy gives the same insight |

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| ENV-01 | Phase 1 | Pending (01-02 host session) |
| ENV-02 | Phase 1 | Pending (01-02 host session) |
| ENV-03 | Phase 1 | Pending (01-02 host session) |
| HARN-01 | Phase 2 | Pending |
| HARN-02 | Phase 2 | Pending |
| HARN-03 | Phase 2 | Pending |
| HARN-04 | Phase 2 | Pending |
| HARN-05 | Phase 2 | Pending |
| MP-01 | Phase 2 | Pending |
| MP-02 | Phase 2 | Pending |
| BM-01 | Phase 3 | Pending |
| BM-02 | Phase 3 | Pending |
| BM-03 | Phase 3 | Pending |
| BS-01 | Phase 3 | Pending |
| BS-02 | Phase 3 | Pending |
| LM-01 | Phase 4 | Pending |
| LM-02 | Phase 4 | Pending |
| LM-03 | Phase 4 | Pending |
| PRES-01 | Phase 5 | Pending |
| PRES-02 | Phase 5 | Pending |
| PRES-03 | Phase 5 | Pending |
| PRES-06 | Phase 5 | Pending |
| PRES-04 | Phase 6 | Pending |
| PRES-05 | Phase 6 | Pending |
| PRES-07 | Phase 6 | Pending |

**Coverage:** 25/25 v1 requirements mapped, no orphans.

---
*Requirements defined: 2026-11-28*
