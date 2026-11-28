<!-- GSD:project-start source:PROJECT.md -->
## Project

**Merge Big and Batch Sort Small (HPCA Project 4)**

CUDA implementations of the GPU Merge Path algorithm (Green, McColl & Bader, ICS 2012) for the Sorbonne Université HPCA course (UM5IN952, L. Abbas Turki). The team is Koshik Seeburrun (P1) and Alejandro Jackson (P2). The deliverables are commented CUDA source code plus presentation slides: a single-block merge, a batched merge of many small pairs, a batched sort of many small arrays, and a multi-block partitioned merge of large arrays, each timed against the array size d.

**Core Value:** Every kernel produces output identical to a CPU reference merge/sort, and its execution time vs d is measured and explained in the slides. A correct, well-commented, timed kernel beats a fast but unverified one.

### Constraints

- **Timeline:** code and slides are due by email to L. Abbas Turki by **9 Dec 2026**; the presentation is **10 Dec 2026**. Leave buffer for rehearsal.
- **Presentation:** at most 16 min including questions (6–7 min results, 2–3 min code, 2–4 min Q&A); speaking time split evenly between the two partners, or all questions go to whoever spoke least.
- **Tech stack:** CUDA C/C++ compiled with `nvcc`; host-side C++ for the references and harness; Python/matplotlib only for plots.
- **Hardware:** a GPU is needed for every run; there is no local CUDA toolchain.
- **Grading:** based on code quality (readable, commented), the oral presentation, and the answers to questions.
<!-- GSD:project-end -->

<!-- GSD:stack-start source:research/STACK.md -->
## Technology Stack

## Recommended Stack
### Core toolchain
| Technology | Version | Purpose | Why |
|------------|---------|---------|-----|
| CUDA C++ / `nvcc` | Whatever the course GPU machine or notebook provides (12.x or 13.x) | Compile the kernels | There is no local toolchain, so we use the installed one. Record `nvcc --version` in the README and in every results CSV. |
| Host C++ | `-std=c++17` (g++ via nvcc) | CPU reference, harness | `std::merge`, `std::sort`, `std::is_sorted` and `<random>` cover everything we need. C++17 works with both CUDA 12 and 13 (CUDA 13 CCCL requires C++17). |
| Single build path: plain `nvcc` command lines inside `.ipynb` cells (`%%writefile` + `!nvcc`) plus a ~15-line `Makefile` that has the same flags | — | Build | The course labs use exactly this (`!nvcc NP.cu -o NP`). The Makefile copies the notebook's flags so a lab machine with a shell works too. **Do not use CMake**: it adds nothing for 4 single-file programs and is one more thing to debug on a machine we don't control. |
### Compile flags (one definition in the Makefile, the same flags in the notebook)
- **`-arch=sm_XX`**: set it to the GPU's compute capability. Get it from `nvidia-smi --query-gpu=name,compute_cap --format=csv`, then hard-code it once. Common values: T4 = sm_75 (Colab free tier), A100 = sm_80, L4 = sm_89, H100 = sm_90. `-arch=native` also works on CUDA ≥11.5. Still record the explicit value so the timings can be reproduced. **The course notebook note:** on Hopper or newer, the course uses `-arch=compute_80 -code=sm_YY`. Follow that if the course GPU is ≥ sm_90.
- **CUDA 13 caveat (MEDIUM, NVIDIA blog plus release notes ToC):** CUDA 13.0 removed offline compilation for architectures below CC 7.5 (Maxwell, Pascal, Volta). If the course GPU is a V100 or a GTX 10xx, the machine must use CUDA 12.x.
- **`-lineinfo`**: lets `compute-sanitizer` and Nsight point to source lines, at no runtime cost. Keep it in timing builds.
- Debug build only: `-G -O0`, used with `compute-sanitizer`. **Never time `-G` builds.**
- Do not use `--use_fast_math`. It is irrelevant for int keys and only confuses the comparison.
### Verification and debugging
| Tool | Purpose | When |
|------|---------|------|
| `CUDA_CHECK(call)` macro (checks the `cudaError_t`, prints file:line + `cudaGetErrorString`, exits) | Every runtime API call | Always |
| `CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());` after each launch | Catches launch-config errors (e.g., threadsPerBlock > 1024) and async faults | In correctness runs. In timing loops, check once after the loop. |
| `compute-sanitizer --tool memcheck` and `--tool racecheck` | Out-of-bounds diagonal searches, shared-memory races in Q1/Q2 | Once per kernel before timing. It ships with the toolkit (HIGH). |
| CPU reference: `std::merge` (Q1, Q2a, Q3), `std::sort` (Q2b), plus a hand-written Algorithm 1 sequential merge for the slides | Bit-exact comparison (`std::equal`) | Every run, on random sizes and the edge cases |
### Timing
| Technology | Purpose | Why |
|------------|---------|-----|
| `cudaEvent_t` (`cudaEventRecord` start/stop around the kernel only, `cudaEventSynchronize`, `cudaEventElapsedTime`) | Kernel time in ms (~0.5 µs resolution) | This is standard and needs no host sync jitter. The course `timer.h` uses `clock()`, which measures **CPU process time**, so it is wrong for async GPU work. Use it only for the CPU reference, or better, `std::chrono::steady_clock`. |
| Protocol: 1 to 3 warm-up launches, then R=20 timed repetitions; report the median (and min); time H2D/D2H copies **separately** | Stable numbers | The first launch includes context and module load costs. |
| One fixed GPU for all runs; log GPU name, CC, driver, `nvcc --version` in the CSV header | Reproducibility | Required by PROJECT.md |
### Data generation (host)
- `std::mt19937` with a **fixed, logged seed**, and `std::uniform_int_distribution<int>`. Sort each of A and B separately with `std::sort`.
- Vary the split |A| vs |B| for a fixed d. Include these edge cases: |A|=0, |B|=0, all-equal keys, many duplicates (tests stable tie-breaking: A wins ties), every A < every B, interleaved, d not a power of two.
- Batches: lay the arrays out contiguously (A_i, B_i in flat buffers with stride d), as Q2a's `Qt/tidx/gbx` indexing assumes.
### Output and plotting
| Library | Version | Purpose |
|---------|---------|---------|
| CSV from C++ (`printf`/`fprintf` to stdout or a file): `question,d,N,threadsPerBlock,numBlocks,rep,ms,gpu,nvcc` | — | Raw results, one row per rep |
| Python 3 + pandas + matplotlib (pre-installed on Colab and in typical Jupyter images) | current | One script `plot.py` → PNG/PDF for the slides: time vs d (log-x), plus throughput (elements/s) |
| Optional: `pip install` nothing else. Seaborn is not needed. | | |
### Baselines (comparison only, never graded kernels)
| Library | Use | Notes |
|---------|-----|-------|
| `thrust::merge` on `thrust::device_vector` | Q1/Q3 baseline | Header-only, ships with the toolkit (CCCL). Time it with the same events. |
| `cub::DeviceMergeSort::SortKeys` or `cub::DeviceSegmentedSort::SortKeys` (batch of N arrays of size d) | Q2b baseline | Segmented sort is the like-for-like comparison for "many small arrays". Both are in CCCL (MEDIUM: exists since CUDA 11.5+, verify the header on the target). |
| `thrust::sort` / `cub::DeviceRadixSort` | Optional reference point | Radix sort is a different algorithm class; label it that way on the slide. |
## Alternatives Considered
| Category | Recommended | Alternative | Why Not |
|----------|-------------|-------------|---------|
| Build | nvcc in notebook + mirror Makefile | CMake (`CUDA` language) | Overkill for 4 files. Version and arch detection fragility on a foreign machine. |
| Timing | CUDA events | `timer.h` `clock()` / `nvprof` | `clock()` measures CPU time. `nvprof` is removed on CC ≥ 8.0. Use Nsight Systems (`nsys`) only if profiling is needed. |
| Run environment | Course GPU machine (or the course's hosted notebook) | Colab free T4 | Colab works as a fallback (sm_75, CUDA preinstalled), but sessions are preemptible and the GPU type can change. If you use it, pin all final timings to one session or GPU type. |
| Profiling | `nsys` / `ncu` (if available) | Nsight Visual Studio on Windows | There is no local GPU. |
## Installation / setup (on the GPU host)
## Open items / unverified
- Course GPU model and CUDA version: **unknown**. Check them before Phase 1, because they decide the `-arch` value and whether CUDA 13 is installed.
- The CUB segmented sort header name and availability on the target toolkit: verify with a 10-line test compile.
## Sources
- [NVIDIA blog: Navigating GPU architecture support (CUDA 13 drops offline compilation < CC 7.5)](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers) (MEDIUM-HIGH)
- [CUDA 13.0 Toolkit Release Notes](https://docs.nvidia.com/cuda/archive/13.0.0/pdf/CUDA_Toolkit_Release_Notes.pdf) (driver ≥580 for 13.x; deprecated-architectures section)
- [Tom's Hardware: CUDA dropping Maxwell/Pascal/Volta](https://www.tomshardware.com/pc-components/gpus/nvidia-to-drop-cuda-support-for-maxwell-pascal-and-volta-gpus-with-the-next-major-toolkit-release) (LOW, corroborating)
- Course lab `Shared_Const_Lab.ipynb` (`!nvcc NP.cu -o NP`; the Hopper `-arch=compute_80 -code=sm_YY` note). `timer.h` (uses `clock()`).
- Training-data knowledge, unverified this session: `-arch=native` (CUDA ≥11.5), `nvprof` deprecation on Ampere+, CUB DeviceSegmentedSort availability.
<!-- GSD:stack-end -->

<!-- GSD:conventions-start source:CONVENTIONS.md -->
## Conventions

Conventions not yet established. Will populate as patterns emerge during development.
<!-- GSD:conventions-end -->

<!-- GSD:architecture-start source:ARCHITECTURE.md -->
## Architecture

Architecture not yet mapped. Follow existing patterns found in the codebase.
<!-- GSD:architecture-end -->

<!-- GSD:skills-start source:skills/ -->
## Project Skills

No project skills found. Add skills to any of: `.claude/skills/`, `.agents/skills/`, `.cursor/skills/`, `.github/skills/`, or `.codex/skills/` with a `SKILL.md` index file.
<!-- GSD:skills-end -->

<!-- GSD:workflow-start source:GSD defaults -->
## GSD Workflow Enforcement

Before using Edit, Write, or other file-changing tools, start work through a GSD command so planning artifacts and execution context stay in sync.

Use these entry points:
- `/gsd-quick` for small fixes, doc updates, and ad-hoc tasks
- `/gsd-debug` for investigation and bug fixing
- `/gsd-execute-phase` for planned phase work

Do not make direct repo edits outside a GSD workflow unless the user explicitly asks to bypass it.
<!-- GSD:workflow-end -->



<!-- GSD:profile-start -->
## Developer Profile

> Profile not yet configured. Run `/gsd-profile-user` to generate your developer profile.
> This section is managed by `generate-claude-profile` -- do not edit manually.
<!-- GSD:profile-end -->
