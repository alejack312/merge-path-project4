# Phase 1: Environment & Code Inventory - Research

**Researched:** 2026-12-01
**Domain:** CUDA toolchain setup on a host we do not control; repo inventory
**Confidence:** MEDIUM (local facts verified; GPU host is unknown by nature)

## Summary

This is a small setup phase. The laptop has no `nvcc`, `g++`, `gcc`, `make` or `nvidia-smi` [VERIFIED: `command -v` in Git Bash this session]. Python is present. So nothing can be compiled locally, not even `tests/test_merge_path_cpu.cpp`. Every compile/run step is a human checkpoint on the GPU host.

The course labs already show the run pattern: notebook cells doing `%%writefile X.cu` then `!nvcc X.cu -o X` [VERIFIED: grep of `.ipynb` files under C:\Users\cuqui\HPCA]. One lab uses `-arch=compute_60 -code=sm_75` (a T4-class target) and another notes "Hopper GPU: add `-arch=compute_80 -code=sm_Yy` when Yy>=90" [VERIFIED: HW_built_Lab.ipynb]. The notebooks contain no saved outputs naming the GPU, so the course GPU model is still unknown [VERIFIED: grep for GPU names returned nothing].

The repo is not empty. `common/` (check.h, cpu_ref.h, cuda_utils.h, data_gen.h, merge_path.cuh; 407 lines incl. tests) and `tests/test_merge_path_cpu.cpp` already exist [VERIFIED: file listing]. They were written for the Phase 2 harness. Nothing in the repo identifies authorship, so whether any of it is Koshik's is unknown. Koshik's separate code (if any) is not in the repo and the inventory needs him.

**Primary recommendation:** One joint session on the GPU host: run a single probe .cu (device query + `__global__` hello + CUB/Thrust include + event timing) and the `nvidia-smi`/`nvcc --version` commands, paste output into README, then freeze the `-arch` value in a Makefile and a notebook cell. Do the Koshik inventory in the same session.

## Architectural Responsibility Map

| Capability | Primary Tier | Secondary | Rationale |
|------------|-------------|-----------|-----------|
| Compile/run CUDA | GPU host (course machine / notebook / Colab) | — | No local toolchain |
| Edit code, planning docs | Laptop | — | Files sync to host by git/upload |
| Build definition | Repo (`Makefile` + notebook cell with same flags) | — | Two entry points, one flag set |
| Environment record | README | results CSV header (Phase 2) | Reproducibility |

## Standard Stack

No new libraries. Toolchain is whatever the host provides.

| Item | Value | Source |
|------|-------|--------|
| Compiler | `nvcc` on host, 12.x or 13.x | [CITED: .planning/research/STACK.md] |
| Flags | `-O3 -std=c++17 -lineinfo -arch=sm_XX` | REQUIREMENTS ENV-03 |
| Baselines | Thrust/CUB from CCCL bundled with toolkit | [CITED: STACK.md; MEDIUM] |
| Build | `Makefile` (~15 lines) + notebook `!nvcc` cell; no CMake | [CITED: STACK.md] |

**Package Legitimacy Audit:** No external packages are installed in this phase. slopcheck not needed. Thrust/CUB ship with the CUDA toolkit.

## Architecture Patterns

### Flow (the one that matters)

```
laptop repo -> (git clone / upload zip) -> GPU host
GPU host: nvidia-smi + nvcc --version -> probe.cu (query, hello, CUB/Thrust, events)
        -> paste output -> README "Environment" section
        -> fix SM value -> Makefile + notebook cell
Koshik: list existing code -> per item MERGED (path) / DISCARDED (reason) -> INVENTORY.md
```

### Host decision order (Claude's discretion; recommend)
1. Course GPU machine/notebook if the team has access today (it is what the assignment is graded against).
2. Otherwise Colab T4 (sm_75). Colab preinstalls the CUDA toolkit; GPU type can change per session, so the probe must be re-run per session and final timings pinned to one session [CITED: STACK.md]. Colab is a fallback, not verified this session [ASSUMED].
Decide by who can show a working `nvidia-smi` first; do not spend time comparing.

### Probe program (single file, `src/probe.cu` or notebook cell)
Contents: `cudaGetDeviceProperties` print (reuse `print_device_info()` from `common/cuda_utils.h`), trivial `__global__` writing `threadIdx.x`, copy back and check, `time_kernel_ms` (existing helper) around it, `#include <thrust/merge.h>`, `<thrust/device_vector.h>`, `<cub/cub.cuh>` and call `thrust::merge` on tiny vectors plus a `cub::DeviceSegmentedSort::SortKeys` size-query call (temp-storage query only is enough to prove header and symbol exist). That single file satisfies ENV-01 and success criterion 4. Wording of header names for the segmented sort is unverified on the target [CITED: STACK.md open item]; the compile is the verification.

### Makefile skeleton (flags must match notebook cell)
```make
SM    ?= 75           # set once from nvidia-smi compute_cap (7.5 -> 75)
NVCC  ?= nvcc
FLAGS := -O3 -std=c++17 -lineinfo -arch=sm_$(SM) -Icommon
all: probe
probe: src/probe.cu common/*.h common/*.cuh
	$(NVCC) $(FLAGS) $< -o $@
```
Add a target per question as they appear. If the host is Hopper or newer follow the course note (`-arch=compute_80 -code=sm_YY`). On a host without `make` (Colab has it; some lab images may not), document the literal nvcc line in README instead; ENV-03 allows either.

### Anti-patterns
- Hard-coding `sm_75` before seeing the host's `compute_cap`.
- Using `timer.h`/`clock()` for GPU time (CPU time; already avoided in `cuda_utils.h`).
- Timing a `-G` build.

## Don't Hand-Roll

| Problem | Use Instead |
|---------|-------------|
| Device info print | existing `print_device_info()` in `common/cuda_utils.h` |
| Error checking/timing | existing `CUDA_CHECK`, `time_kernel_ms` |
| Arch detection logic in Makefile | one hard-coded `SM` variable, set by hand |

## Existing Code Inventory (ENV-02) - what is known

| Path | Lines | Status |
|------|-------|--------|
| `common/check.h`, `cpu_ref.h`, `data_gen.h` | 38 / 42 / 40 | Present; HARN-01/02 material. Disposition: KEEP (planner should list as "already in repo"), content review belongs to Phase 2 |
| `common/cuda_utils.h` | 87 | Present; has CUDA_CHECK, events median timer, device info. KEEP |
| `common/merge_path.cuh` | 93 | Present; diagonal search, A-wins tie rule. KEEP (MP-01 is Phase 2) |
| `tests/test_merge_path_cpu.cpp` | 107 | Present; CPU-only test needing g++, not runnable on laptop. Run it on the host as a bonus check |
| Koshik's own code (any .cu, notebook, partial Q1/Q2) | unknown | HUMAN CHECKPOINT: Koshik lists files; each is MERGED (target path) or DISCARDED (one-line reason). Record in `.planning/phases/01-environment-code-inventory/INVENTORY.md` |

Note: nothing in `common/` has been compiled with nvcc yet [VERIFIED: no nvcc locally]. Compile errors there are likely on first host run; fixing trivial ones in this phase is in scope only as far as the probe needs `cuda_utils.h`.

## Common Pitfalls

1. **Wrong `-arch`.** Compiles but fails at run with "no kernel image" or silently falls back to JIT. Avoid: derive from `nvidia-smi --query-gpu=name,compute_cap --format=csv`; check the probe prints the same sm.
2. **CUDA 13 on an old GPU.** CUDA 13 drops offline compilation below CC 7.5 [CITED: NVIDIA blog via STACK.md; MEDIUM]. If host is V100/Pascal, it needs 12.x.
3. **Colab GPU changes between sessions.** Re-run probe each session; log GPU in every CSV.
4. **Notebook `%%writefile` drift vs repo files.** Treat repo as truth; notebook cell should `git clone` or upload and call the same flags.
5. **Windows line endings / CRLF in Makefile or sh scripts uploaded from the laptop.** Use LF in Makefile (tab-indented recipe lines).
6. **Phase is past due (target 30 Nov).** Phase 2 started implicitly; keep this phase to one session, do not gold-plate.

## Assumptions Log

| # | Claim | Section | Risk if Wrong |
|---|-------|---------|---------------|
| A1 | Colab provides nvcc + T4 by default | Host decision | Team must install toolkit or pick another host |
| A2 | `cub::DeviceSegmentedSort` exists in the host's CCCL | Probe | Q2b baseline falls back to `DeviceMergeSort`/`thrust::sort` per segment |
| A3 | Existing `common/` was not authored by Koshik | Inventory | Inventory table needs correcting |

## Environment Availability

| Dependency | Needed For | Available (laptop) | Fallback |
|------------|-----------|--------------------|----------|
| nvcc | all CUDA builds | no | GPU host |
| GPU / nvidia-smi | every run | no | GPU host |
| g++ / make | CPU test, Makefile | no | GPU host (Linux) |
| Python 3 | plot.py later | yes | — |

Blocking: a GPU host must be confirmed by a human; there is no fallback to local execution. Course machine access details are unknown (labs show no SSH/slurm info).

## Validation Architecture

Setup phase; no test framework needed. Checks are command outputs pasted into the README or a log.

| Req | Behavior | Type | Command (on host) | Exists |
|-----|----------|------|-------------------|--------|
| ENV-01 | probe compiles, runs, prints GPU/sm | smoke | `./probe` prints `GPU: ... (sm_XX)` and `PASS` | Wave 0: write probe.cu |
| ENV-01 | nvcc version recorded | manual | `nvcc --version`; README contains the release line | README |
| ENV-03 | make builds with required flags | smoke | `make -n probe \| grep -- "-O3 -std=c++17 -lineinfo -arch=sm_"` then `make probe` | Wave 0: Makefile |
| ENV-03 | notebook flags equal Makefile flags | manual diff | compare strings by eye/grep | — |
| ENV-02 | every code item has disposition | manual | INVENTORY.md has no row without MERGED/DISCARDED | Wave 0 |
| Criterion 4 | CUB/Thrust headers compile | smoke | probe includes them and builds | in probe.cu |
| Bonus | existing CPU test passes | unit | `g++ -O2 -std=c++17 -Icommon tests/test_merge_path_cpu.cpp -o t && ./t` | exists |

Sampling: after the probe builds once, the phase gate is: README Environment section filled, INVENTORY.md complete, `make probe && ./probe` output pasted.

## Security Domain

Not applicable in a meaningful way (no network services, no user data). Only note: do not paste host credentials or tokens into README/logs.

## Open Questions

1. Which GPU host? Needs the team's answer (course machine access vs Colab). Plan as a human decision checkpoint, first task.
2. What code does Koshik have, and where? Human checkpoint.
3. Is `make` available on the chosen host? Probe with `command -v make`; otherwise use the documented nvcc line.

## Sources

- Local verification this session: tool availability, repo listing, course notebook grep (HIGH for local facts)
- `.planning/research/STACK.md` (project research; MEDIUM, includes unverified items flagged there)
- Course lab `Session1/TS2HWbuilt/HW_built_Lab.ipynb` (arch note, nvcc usage)
- No web lookups were done; CUDA 13 arch-support and CUB header claims are carried over from STACK.md unverified in this session.

## Metadata

**Confidence:** local facts HIGH; GPU host facts unknown; CUB/Thrust and CUDA-13 claims MEDIUM.
**Research date:** 2026-12-01. Valid until: submission (9 Dec).
