# Phase 2: Harness & Q1 Single-Block Merge - Research

**Researched:** 2026-12-01
**Domain:** CUDA single-block merge via Merge Path diagonal search; test/timing harness
**Confidence:** HIGH on repo state and algorithm (read the code and the PDF directly); MEDIUM on CUDA tool behavior (training knowledge, not re-fetched)

## User Constraints
No CONTEXT.md exists for this phase (phase dir was empty). Constraints come from ROADMAP/REQUIREMENTS/STATE:
- Locked (STATE.md): tie rule is A wins on equal keys everywhere, `std::merge` is the oracle; tpb = (1024/d)*d.
- Mode mvp. Owners: joint harness; Q1 Koshik primary, Alejandro review. Target 1 Dec; code freeze about 6 Dec; submission 9 Dec.
- Out of scope: Thrust/CUB inside graded kernels, generic key types/key-value pairs, CMake.

## Project Constraints (from CLAUDE.md)
- CUDA C++ with `nvcc`, host C++17. Build flags `-O3 -std=c++17 -lineinfo -arch=sm_XX`; Makefile mirrors the notebook `!nvcc` cells. No CMake.
- Timing with `cudaEvent_t`, never `clock()`/`timer.h`; copies timed separately; never time `-G` builds.
- Record GPU name, CC, `nvcc --version` in CSV.
- No local GPU: all nvcc/GPU steps are human-verify checkpoints.
- Code must be commented (graded on readability). Global rule: run type/lint/tests before done (here: host g++ test + GPU run).

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|------------------|
| HARN-01 | common/ with CUDA_CHECK, seeded sorted-array gen, CPU refs | DONE: `cuda_utils.h`, `data_gen.h`, `cpu_ref.h` exist and read correct. Only review needed |
| HARN-02 | Exact compare, PASS/FAIL + first mismatch index | DONE in `check.h` (`check_equal`). Needs wiring into the Q1 GPU driver |
| HARN-03 | Edge-case suite | PARTIAL: exists in `tests/test_merge_path_cpu.cpp` for CPU-simulated search only. Must be factored into a shared suite and run against the GPU kernel for every n in 1..1024 |
| HARN-04 | Event timing, warm-up, >=10 reps, median, copies excluded, CSV + GPU name | PARTIAL: `time_kernel_ms` does warm-up + median (default 20 reps, copies excluded by construction). MISSING: CSV append, GPU name accessor (only printed), header with nvcc/CC |
| HARN-05 | compute-sanitizer memcheck + racecheck | MISSING: need reusable script/Makefile target; needs GPU host |
| MP-01 | Single `__host__ __device__` diagonal search, A wins ties | DONE: `merge_path.cuh` `diag_search` (verified below). Needs only an enforcement check (grep that no other search exists) |
| MP-02 | `mergeSmall_k`, one block, one thread per diagonal, all sizes 1..1024 | MISSING: no `.cu` file exists at all |
</phase_requirements>

## Summary

The repo already contains most of the harness and the shared search; the real missing work is (a) the Q1 kernel and driver `.cu`, (b) a CSV writer, (c) a sanitizer script and Makefile, and (d) wiring the existing edge-case suite to the GPU for n = 1..1024. Nothing in this phase needs an external library. The whole phase is small: about 4 new files.

I read `diag_search` line by line and it is correct: bounds `lo = max(0, k-nB)`, `hi = min(k, nA)`; every probe has `lo <= i < hi <= nA` and `1 <= j = k-i <= nB`, so A[i] and B[j-1] are always in range; `A[i] <= B[j-1]` moves `lo` right (A wins ties); the loop terminates because the interval shrinks every iteration. `merge_path_element` is also correct (`takeA` when B exhausted or `A[a] <= B[b]`). It is a different formulation from the PDF's Algorithm 2 (1-D binary search on the A-count instead of the (x,y) K/P walk) but computes the same intersection; this is a good thing (fewer off-by-one hazards) but must be stated on the slide and in comments, since the course expects Algorithm 2. [VERIFIED: read common/merge_path.cuh]

**Primary recommendation:** Add `src/q1_merge_small.cu` (kernel plus driver) reusing `merge_path_element`/`diag_search` and the existing helpers; add a tiny `common/csv_log.h`; add `scripts/sanitize.sh`; run the existing CPU test first (on any machine with g++, there is none locally), then the GPU run as human-verify checkpoints.

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary Tier | Rationale |
|------------|-------------|----------------|-----------|
| Diagonal search | Device (and host for tests) | - | One `MP_HD` function, called per thread; compiled as plain C++ for CPU test |
| Single-block merge | GPU kernel, 1 block | - | One thread per output element, k = threadIdx.x |
| Input generation, CPU oracle, compare | Host | - | `data_gen.h`, `cpu_ref.h`, `check.h` |
| Timing | Host, with CUDA events | GPU | Events bracket kernel only |
| CSV logging | Host | - | Append row per timed run |
| Sanitizer run | Shell script on GPU host | - | `compute-sanitizer` wraps the Q1 binary |

## Standard Stack

### Core
| Tool | Version | Purpose | Why |
|------|---------|---------|-----|
| nvcc / CUDA | course GPU host's (12.x or 13.x; unknown until Phase 1) | Build Q1 | Required; no local toolchain |
| g++ | any with C++17 | Run `tests/test_merge_path_cpu.cpp` | Test is plain C++ |
| compute-sanitizer | ships with toolkit | memcheck, racecheck (add synccheck) | HARN-05 |
| std::merge | C++17 | Oracle | Stable, A-first on ties |

No external packages are installed in this phase, so no Package Legitimacy Audit is needed. (Python/matplotlib belong to Phase 5.)

## Architecture Patterns

### Data flow
```
seed -> data_gen (sorted A, B) -> cpu_merge -> want
                  |
          cudaMemcpy H2D -> dA,dB -> mergeSmall_k<<<1,nA+nB>>> -> dM
                                          |  (each thread k: merge_path_element)
          cudaMemcpy D2H <- dM -> got -> check_equal(got, want) -> PASS/FAIL idx
          timing path: time_kernel_ms(launch lambda) -> median -> csv_append
```

### Recommended structure (additions only)
```
common/csv_log.h        # append one row; write header if file new
src/q1_merge_small.cu   # mergeSmall_k + main: suite for n=1..1024, optional timed run
scripts/sanitize.sh     # compute-sanitizer memcheck + racecheck (+synccheck) wrapper, reused by Q2/Q3
Makefile                # q1, test_cpu, sanitize targets (Phase 1 may already own Makefile: extend, do not fork)
results/                # q1.csv
```
Check Phase 1 outputs first (its dir is empty at research time; ENV-03 owns the Makefile). If a Makefile exists by planning time, extend it.

### Pattern: mergeSmall_k
**What:** blockDim.x = n = |A|+|B| (<=1024), one thread per output. The simplest correct version reads A and B straight from global memory; the PITFALLS file blesses this as an acceptable first version. Shared staging is optional (v2 EXT-01). Recommended: stage A and B into shared memory (n <= 1024 ints total, 4 KB), then `__syncthreads()` unconditionally, then search. This is what the slides' "single block" story wants and it is cheap.
```cuda
// Source: pattern built on common/merge_path.cuh (repo) + CUDA programming guide shared-memory idiom
__global__ void mergeSmall_k(const int* A, int nA, const int* B, int nB, int* M)
{
    __shared__ int sA[1024], sB[1024];            // nA + nB <= 1024 so each fits
    int k = threadIdx.x;
    for (int i = k; i < nA; i += blockDim.x) sA[i] = A[i];   // loop, not "if (k < nA)": blockDim may be < nA only if misconfigured; keeps it robust
    for (int j = k; j < nB; j += blockDim.x) sB[j] = B[j];
    __syncthreads();                               // unconditional: never after an early return
    if (k < nA + nB) M[k] = merge_path_element(sA, nA, sB, nB, k);
}
// launch: mergeSmall_k<<<1, nA + nB>>>(dA, nA, dB, nB, dM);  guard n>=1; n=0 would be an invalid launch (0 threads)
```
Notes: launch with exactly n threads (n in 1..1024); skip the launch for n = 0 (nothing to merge; the "both empty" case is a host-side no-op, assert the CPU result is empty). Because shared arrays are `int[1024]` and A/B pointers into them are plain `const int*`, `merge_path_element<int>` works unchanged.

### Anti-patterns
- A second copy of the search inside the `.cu` (violates MP-01/success criterion 2). Verify with `grep -rn "diag_search\|A\[.*\] <\|<= B" src/ common/`.
- `__syncthreads()` after `if (k >= n) return;` (divergent barrier). Use predicated work.
- Timing with `-G`, or timing the copies.

## Don't Hand-Roll
| Problem | Don't Build | Use Instead |
|---------|-------------|-------------|
| Median | custom sort | existing `time_kernel_ms` (nth_element) |
| Compare | custom loop | existing `check_equal` |
| Oracle | own merge | `cpu_merge` (std::merge) |
| Error checking | ad-hoc | `CUDA_CHECK`, `CUDA_CHECK_LAUNCH` |

## Current Repo State: Done vs Missing (the key planning input)

| File | State | Review notes |
|------|-------|--------------|
| `common/merge_path.cuh` | Complete, correct, header-only, `MP_HD` works under g++ and nvcc | Uses `<=` (A wins). `T` must support `<=`. Note `__forceinline__` plus `__host__ __device__` fine. Comment should note the difference from PDF Algorithm 2 and Algorithm 1 (which takes B on ties) |
| `common/check.h` | Complete | Prints first mismatch index with values; also size mismatch. Casts to `long long` for print |
| `common/cpu_ref.h` | Complete (`cpu_merge`, `cpu_sort_batch`) | `cpu_sort_batch` is for Q2b |
| `common/data_gen.h` | Complete | `random_sorted(n, maxKey, rng)`. Missing helpers for structured cases (all A<B etc.); the test builds them inline |
| `common/cuda_utils.h` | Mostly complete | `time_kernel_ms` returns median only (upper median for even reps). `print_device_info` prints but does not return the name, CC or nvcc version, so the CSV cannot use it. Add `device_name()` (or a struct) and `CUDART_VERSION`/`__CUDACC_VER_MAJOR__` macros for nvcc version. Optionally return min too (PITFALLS suggests `min_ms`) |
| `tests/test_merge_path_cpu.cpp` | Complete for CPU simulation | Covers HARN-03 sizes {1,31,32,33,511,512,1023,1024} but NOT all n in 1..1024 and not on GPU. Includes a stability test. Cannot run locally: no g++ |
| `src/*.cu`, CSV writer, Makefile, sanitize script | MISSING | New work |

Gap in coverage vs success criterion 1: "every size 1..1024" needs a loop over all n with several splits per n (e.g. nA in {0, 1, n/2, n/7, n-1, n}) and key ranges {3, 1e6}. Cost: 1024 sizes x ~6 splits x 2 ranges ~ 12k launches, each tiny; fine (seconds). Keep device buffers allocated once at max size and reuse. Put the edge-case builder in a header (e.g. `common/edge_cases.h`) used by both the CPU test and the GPU driver so the suites cannot drift.

## Common Pitfalls

### Pitfall 1: Tie-rule mismatch with PDF Algorithm 1
PDF Algorithm 1 takes A only when `A[i] < B[j]` (B wins ties); Algorithm 2 and the repo take A on ties. Int keys give identical outputs, so tests never expose it. Stability is only observable with tagged keys; the CPU test has such a check but the GPU run does not. Keep one rule; state it on the slide. [VERIFIED: Proj2026.pdf text and PITFALLS.md]

### Pitfall 2: n = 0 and zero-thread launches
`<<<1, 0>>>` is an invalid-configuration error; `|A|=|B|=0` must skip the launch. Also `new`/`cudaMalloc` of 0 bytes. Handle on host.

### Pitfall 3: Barrier in divergent code
See anti-pattern. racecheck/synccheck catch it.

### Pitfall 4: Reading uninitialized shared/global memory
If sA/sB are filled only for `i < nA` that is fine because the search never reads beyond `nA`/`nB` (proved above). memcheck would not flag it anyway (shared is not initcheck-ed by default); use `--tool initcheck` optionally.

### Pitfall 5: Timing on a tiny kernel
Q1 at n <= 1024 takes microseconds; event resolution ~0.5 us. Median of 20 reps is adequate but report in microseconds or ms with 4+ decimals; a size sweep for Q1 is optional (spec asks only a timed run). Do the timed run at a few sizes (e.g. 32, 256, 1024).

### Pitfall 6: Running sanitizer over the full 1..1024 suite
compute-sanitizer slows execution a lot (racecheck especially, often 10-100x+). Running 12k launches under racecheck may take minutes or more. Add a `--quick` mode (sizes {1,2,31,32,33,511,512,1023,1024} and a few splits) for sanitizer runs; run full suite without sanitizer. [ASSUMED: slowdown magnitude]

### Pitfall 7: Editing files on the GPU host (Colab `%%writefile` stale files)
Build from a repo copy; log commit/GPU name in CSV. (PITFALLS.md)

## Code Examples

### CSV logging (new `common/csv_log.h`)
```cpp
// Appends one row; writes the header only when the file is empty/new.
// Columns (from PITFALLS.md): gpu,cc,nvcc,question,d,nA,nB,tpb,reps,median_ms,min_ms,correct,seed
inline void csv_append(const char* path, const char* header, const std::string& row) {
    FILE* f = std::fopen(path, "a+");           // "a+" so ftell works for the empty check
    if (!f) { std::perror(path); std::exit(1); }
    if (std::ftell(f) == 0) std::fprintf(f, "%s\n", header);
    std::fprintf(f, "%s\n", row.c_str());
    std::fclose(f);
}
```
GPU name: `cudaGetDeviceProperties(&p, dev); p.name` (quote it if it contains commas; names normally do not). [ASSUMED: ftell after "a+" open returns end-of-file position on glibc; on some libcs it is 0 until first write. Safer: `fseek(f,0,SEEK_END)` before `ftell`.]

### Sanitizer script (`scripts/sanitize.sh`)
```bash
#!/usr/bin/env bash
# Usage: scripts/sanitize.sh ./q1 [args]   -- reused by Q2a, Q2b, Q3
set -e
for tool in memcheck racecheck synccheck; do
  echo "== compute-sanitizer --tool $tool"
  compute-sanitizer --tool "$tool" --error-exitcode 1 "$@"
done
```
`--error-exitcode` makes failures scriptable. [CITED: NVIDIA compute-sanitizer docs, docs.nvidia.com/compute-sanitizer — flag from training knowledge; verify with `compute-sanitizer --help` on the host]. Build for sanitizing with `-lineinfo` (already in flags); `-G` optional.

### Build commands
```bash
# host-only CPU test (GPU not needed)
g++ -O2 -std=c++17 -Wall -Wextra -I common tests/test_merge_path_cpu.cpp -o test_cpu && ./test_cpu
# Q1 on GPU host
nvcc -O3 -std=c++17 -lineinfo -arch=sm_XX -I common src/q1_merge_small.cu -o q1 && ./q1
```

## State of the Art
Algorithm unchanged since Green et al. 2012. The 1-D search over the A-count (as in `diag_search`) is the common modern formulation (used by moderngpu/CUB-style merge-path partitioning); the PDF's K/P form is an equivalent 2-D walk. [ASSUMED: from training knowledge; not re-verified]

## Assumptions Log
| # | Claim | Section | Risk if Wrong |
|---|-------|---------|---------------|
| A1 | racecheck slowdown makes full suite impractical | Pitfalls 6 | Low: just run the quick mode |
| A2 | `--error-exitcode` flag name/behavior | Code examples | Low: check `--help` on host |
| A3 | `ftell` after `a+` | Code examples | Low: use fseek first |
| A4 | 1-D search matches moderngpu/CUB formulation | State of art | None for correctness; affects only slide wording |
| A5 | Course GPU/CUDA version unknown (Phase 1 pending) | Stack | `-arch` value; blocks every GPU checkpoint |

## Open Questions (RESOLVED)
1. **Which GPU host and `-arch`?** Phase 1 had not produced output (its dir is empty). Planner must treat all GPU steps as human-verify checkpoints and parameterize `ARCH` in the Makefile.
   **RESOLVED:** SM is a Makefile parameter and every GPU step is a human-verify checkpoint (plans 02-02, 02-03, 02-04).
2. **Is Koshik's own Q1 code to be merged?** ENV-02 inventory pending. If his `mergeSmall_k` exists, review it against `merge_path.cuh` instead of writing a second one; any private search copy must be deleted.
   **RESOLVED:** conditional review-or-write step in 02-02 Task 1, driven by Phase 1 INVENTORY.md.
3. **How strict is "median of >=10 reps"?** `time_kernel_ms` default 20; fine.
   **RESOLVED:** `time_kernel_stats` clamps reps to at least 10 (02-03 Task 1).

## Environment Availability
| Dependency | Required By | Available | Version | Fallback |
|------------|------------|-----------|---------|----------|
| g++ / host C++ compiler | CPU test | no (Git Bash, WSL Ubuntu-20.04: not installed; no clang/cl/zig) | - | `sudo apt install g++` in WSL (not tried); or run on GPU host/Colab; docker is installed (daemon not verified) so `docker run gcc` is another route |
| nvcc / GPU | Q1 run, timing, sanitizer | no | - | Human-verify checkpoint on GPU host |
| compute-sanitizer | HARN-05 | no (ships with toolkit on GPU host) | - | None; human-verify |
| python3 | not needed this phase | yes (3.11-3.13) | - | - |

**Blocking for autonomous verification:** nothing can be compiled locally; the CPU test is the cheapest thing to unblock (install g++ in WSL, one command), and it gives the first real check of `merge_path.cuh` and the suite before any GPU time.

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | none (plain C++ `main`, PASS/FAIL lines, nonzero exit on failure) |
| Config file | none; Makefile targets |
| Quick run command | `g++ -O2 -std=c++17 -Wall -Wextra -I common tests/test_merge_path_cpu.cpp -o test_cpu && ./test_cpu` |
| GPU run command | `nvcc -O3 -std=c++17 -lineinfo -arch=sm_XX -I common src/q1_merge_small.cu -o q1 && ./q1` |
| Full suite command | `./q1 --all` (n=1..1024, all splits) then `scripts/sanitize.sh ./q1 --quick` |

### Phase Requirements -> Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| MP-01 | search correct, A wins ties, only one copy | host unit + grep | `./test_cpu`; `grep -rn "while (lo < hi)" common src` returns 1 hit | test exists; grep check new |
| HARN-01 | helpers compile and work | host compile | `g++ ... test_merge_path_cpu.cpp` | exists, not yet run |
| HARN-02 | mismatch reported with first index | unit: inject a corrupted output, expect FAIL line with index | new negative test in CPU test | Wave 0 |
| HARN-03 | edge cases | host + GPU | `./test_cpu`; `./q1 --all` | CPU partial; GPU new |
| MP-02 | mergeSmall_k correct all n 1..1024 | GPU integration | `./q1 --all` prints PASS only | new (GPU checkpoint) |
| HARN-04 | CSV row with median, GPU name | GPU smoke | `./q1 --time && tail -1 results/q1.csv` contains GPU name, reps>=10 | new (GPU checkpoint) |
| HARN-05 | sanitizer clean | GPU | `scripts/sanitize.sh ./q1 --quick` exit 0 | new (GPU checkpoint) |

### Sampling Rate
- Per task commit: `./test_cpu` (once g++ available)
- Per wave merge: GPU `./q1 --all` (human checkpoint)
- Phase gate: all of the above plus sanitizer green

### Wave 0 Gaps
- [ ] Install/obtain a host C++ compiler (blocks even the CPU test)
- [ ] `common/edge_cases.h` shared by CPU test and GPU driver
- [ ] Negative test proving `check_equal` reports the first bad index
- [ ] `common/csv_log.h`, `device_name()` accessor, `scripts/sanitize.sh`, Makefile targets

## Security Domain
Not applicable beyond hygiene: no network, auth or untrusted input (security_enforcement not set; local CLI program with fixed generated inputs). Only relevant control: bounds safety, covered by memcheck (V5-equivalent). No ASVS categories apply.

## Sources
### Primary (HIGH)
- Repo files read this session: `common/*.h`, `common/merge_path.cuh`, `tests/test_merge_path_cpu.cpp`, `.planning/{REQUIREMENTS,STATE,ROADMAP,config}`, `research/PITFALLS.md`, `research/STACK.md` (via CLAUDE.md)
- `Proj2026.pdf` section 4 (Algorithms 1 and 2, Q1 text): "For |A|+|B| <= 1024, write a kernel mergeSmall_k that merges A and B using only one block of threads. (8 points)"
### Tertiary (LOW)
- CUDA/compute-sanitizer behavior from training knowledge; not re-fetched (Context7 not used; no library API risk in this phase)

## Metadata
**Confidence:** stack HIGH, architecture HIGH, pitfalls MEDIUM-HIGH
**Research date:** 2026-12-01
**Valid until:** end of project (9 Dec 2026)
