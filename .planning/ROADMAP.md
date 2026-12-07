# Roadmap: Merge Big and Batch Sort Small (HPCA Project 4)

## Overview

Four CUDA kernels built on one merge-path diagonal search. First we get a GPU host working and bring in Koshik's existing code. Then we build the shared harness and Q1, which checks the search against a CPU oracle. After that, Phases 3 and 4 run in parallel using the owner split from the team planning doc: Alejandro builds Q2a while Koshik builds the Q3 partition kernel, then Koshik builds Q2b while Alejandro builds the Q3 merge kernel. The Q3 split-point array (aSplit[]) is the interface between the two Q3 halves, so agree on it at the start of Phase 4. The work ends with measurement and plots, then slides, rehearsal and submission on 9 Dec 2026 for the talk on 10 Dec.

## Phases

- [x] **Phase 1: Environment & Code Inventory** - GPU host chosen and working, Koshik's code merged, build command fixed (target 30 Nov)
- [x] **Phase 2: Harness & Q1 Single-Block Merge** - Shared search, CPU oracle, edge-case suite and verified mergeSmall_k (target 1 Dec)
- [x] **Phase 3: Q2a Batch Merge then Q2b Batch Sort** - Batched small merges and sorts, verified and swept over d (track A, 2-5 Dec)
- [x] **Phase 4: Q3 Large Partitioned Merge** - Two-stage partition + merge for large arrays, verified and swept over d (track B, 2-5 Dec)
- [ ] **Phase 5: Measurement, Plots & README** - Final sweep on one GPU, figures, GB/s, baselines, README (code freeze 6 Dec)
- [ ] **Phase 6: Slides, Rehearsal & Submission** - Talk built, rehearsed twice, materials emailed (6-9 Dec)

## Phase Details

### Phase 1: Environment & Code Inventory
**Goal**: The team can compile and time a CUDA kernel on one chosen GPU, and every piece of code that already exists is accounted for
**Mode:** mvp
**Target date**: 2026-11-30
**Depends on**: Nothing (first phase)
**Owners**: Joint (Koshik + Alejandro)
**Requirements**: ENV-01, ENV-02, ENV-03
**Success Criteria** (what must be TRUE):
  1. A hello-kernel compiles and runs on the chosen GPU host, and the README records the GPU name, compute capability and nvcc version
  2. Running `make` (or the documented nvcc command) builds with `-O3 -std=c++17 -lineinfo -arch=sm_XX` for that GPU
  3. Koshik's existing code is listed, and each item is either merged into the repo or marked discarded
  4. The CUB/Thrust headers compile on the target host, which confirms the baselines are available
**Plans**: TBD
**Research flag**: GPU model, CUDA version and CUB availability are unknown

### Phase 2: Harness & Q1 Single-Block Merge
**Goal**: One shared, verified diagonal search and a single-block merge that matches std::merge on every edge case
**Mode:** mvp
**Target date**: 2026-12-01
**Depends on**: Phase 1
**Owners**: Joint harness; Q1 `mergeSmall_k`: Koshik (primary), Alejandro (review)
**Requirements**: HARN-01, HARN-02, HARN-03, HARN-04, HARN-05, MP-01, MP-02
**Success Criteria** (what must be TRUE):
  1. Running Q1 prints PASS for every size from 1 to 1024 across the full edge-case suite (empty A or B, disjoint ranges, all keys equal, keys in 0..3, uneven splits). A failing run prints the first mismatching index
  2. `merge_path.cuh` holds the only diagonal search, and it uses one tie rule (A wins equal keys)
  3. A timed Q1 run appends a CSV row with the median of at least 10 event-timed repetitions after a warm-up, host-device copies excluded, and the GPU name
  4. `compute-sanitizer` memcheck and racecheck report no errors on mergeSmall_k. Later kernels reuse the same sanitizer command
**Plans**: 4 plans
  - [ ] 02-01-PLAN.md — Shared edge-case header, check_equal first-bad-index, CPU suite for n=1..1024, test_cpu target (wave 1)
  - [ ] 02-02-PLAN.md — mergeSmall_k kernel + driver (--all/--quick), GPU run, tagged stability (wave 2)
  - [ ] 02-03-PLAN.md — Event timing stats, CSV appender, `q1 --time` (wave 3)
  - [ ] 02-04-PLAN.md — compute-sanitizer script and `make sanitize` (wave 3)

### Phase 3: Q2a Batch Merge then Q2b Batch Sort
**Goal**: Many small pairs are merged and many small arrays are sorted in one launch each, both correct, timed and explained across d
**Mode:** mvp
**Target date**: 2026-12-05 (track A, starts 2 Dec, parallel with Phase 4)
**Depends on**: Phase 2
**Owners**: Q2a `mergeSmallBatch_k`: Alejandro (primary), Koshik (review); Q2b `sortSmallBatch_k`: Koshik (primary), Alejandro (review)
**Requirements**: BM-01, BM-02, BM-03, BS-01, BS-02
**Success Criteria** (what must be TRUE):
  1. mergeSmallBatch_k prints PASS for N=1001 and d in {2, 3, 100, 1000, 1024}, with numBlocks both too small and too large
  2. The README contains a written explanation of why Qt, tidx and gbx are needed, ready to reuse on a slide
  3. sortSmallBatch_k output matches std::sort for every array, including non-power-of-two d, and is clean under compute-sanitizer
  4. The CSV holds timing rows for d = 2..1024 (plus non-powers of two) at fixed N for both kernels, each with a one-paragraph explanation of the curve
**Plans**: TBD

### Phase 4: Q3 Large Partitioned Merge
**Goal**: One large sorted pair is merged correctly by a partition stage plus a per-block shared-memory merge, timed stage by stage up to device memory limits
**Mode:** mvp
**Target date**: 2026-12-05 (track B, starts 2 Dec, parallel with Phase 3)
**Depends on**: Phase 2
**Owners**: Joint: Koshik writes the partition kernel, Alejandro writes the merge kernel, then each reviews the other's
**Requirements**: LM-01, LM-02, LM-03
**Success Criteria** (what must be TRUE):
  1. The partition + merge output matches std::merge, including at tile boundaries (multiples of T) and with keys drawn from 0..3
  2. A run at the largest d that fits in device memory (capped with cudaMemGetInfo) passes using 64-bit offsets
  3. The CSV holds rows for d from 2^16 to the largest feasible d, with partition and merge times recorded separately and a naive single-index version for comparison
  4. A written explanation of the curve's shape exists
**Plans**: TBD
**Research flag**: re-read Green et al. before quoting it on slides

### Phase 5: Measurement, Plots & README
**Goal**: All results come from one scripted sweep on one GPU and are turned into figures, bandwidth figures and baselines, with a complete README at code freeze
**Mode:** mvp
**Target date**: 2026-12-06 (code freeze)
**Depends on**: Phase 3, Phase 4
**Owners**: Alejandro (primary), Koshik (review)
**Requirements**: PRES-01, PRES-02, PRES-03, PRES-06
**Success Criteria** (what must be TRUE):
  1. Running `scripts/plot.py` on the CSV produces the time-vs-d figures for Q2a, Q2b and Q3
  2. The figures or a table report effective GB/s next to the measured device-to-device memcpy bandwidth
  3. thrust::merge (Q3) and CUB segmented sort (Q2b) timings appear as clearly labelled baselines
  4. A newcomer can follow the README to build, run and read the outputs. It names the GPU used, and all code is commented
**Plans**: TBD

### Phase 6: Slides, Rehearsal & Submission
**Goal**: An 8-10 minute talk with an even speaking split is rehearsed, and the slides and source are delivered by 9 Dec
**Mode:** mvp
**Target date**: 2026-12-09 (talk 2026-12-10)
**Depends on**: Phase 5
**Owners**: Joint; Koshik presents Q1 and Q2b, Alejandro presents Q2a and Q3
**Requirements**: PRES-04, PRES-05, PRES-07
**Success Criteria** (what must be TRUE):
  1. The deck has 5-6 results slides plus code-explanation slides, each with a named speaker, and the speaking time is split evenly
  2. Two timed rehearsals each finish in 8-10 minutes, and each partner answers mock questions on the other's kernels
  3. The slides PDF and a source archive have been emailed to L. Abbas Turki on or before 9 Dec 2026
**Plans**: TBD
**UI hint**: yes

## Progress

**Execution order:** 1 -> 2 -> (3 || 4) -> 5 -> 6

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Environment & Code Inventory | done | Complete | 2026-12-07 |
| 2. Harness & Q1 Single-Block Merge | done | Complete (unified harness) | 2026-12-07 |
| 3. Q2a Batch Merge then Q2b Batch Sort | done | Complete (Koshik kernels, verified) | 2026-12-07 |
| 4. Q3 Large Partitioned Merge | done | Complete (Koshik kernel, verified to 2^29) | 2026-12-07 |
| 5. Measurement, Plots & README | mostly done | Final L4 run (verify, sanitize, sweeps, plots) in results/l4 and results/RESULTS_L4.md; Thrust baseline done. Open: CUB segmented-sort baseline for Q2b, memcpy reference bandwidth | - |
| 6. Slides, Rehearsal & Submission | in progress | Deck built (title + 6 result slides) with L4 numbers and figures, pptx and Google Slides. Open: speaker names, two rehearsals, email by 9 Dec | - |
