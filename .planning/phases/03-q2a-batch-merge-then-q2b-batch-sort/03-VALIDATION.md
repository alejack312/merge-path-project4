---
phase: 3
slug: q2a-batch-merge-then-q2b-batch-sort
status: draft
nyquist_compliant: true
wave_0_complete: false
created: 2026-12-01
---

# Phase 3 - Validation Strategy

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | Plain C++/CUDA executables printing PASS/FAIL via `check_equal` (no gtest) |
| **Config file** | none; `q2a.mk`, `q2b.mk` (fragments using the shared Makefile's SM/NVCC/FLAGS; included from Makefile by Plan 03) |
| **Quick run command** | `g++ -O2 -std=c++17 -Wall -Wextra -I common tests/test_batch_cpu.cpp -o test_batch_cpu && ./test_batch_cpu && g++ -O2 -std=c++17 -Wall -Wextra -I common tests/test_batch_sort_cpu.cpp -o test_batch_sort_cpu && ./test_batch_sort_cpu` |
| **Full suite command** | `make q2a q2b SM=<sm> && ./q2a --verify && ./q2b --verify && make q2a_sanitize q2b_sanitize SM=<sm>` (before Plan 03 adds the includes: `make -f Makefile -f q2a.mk ...`) |
| **Estimated runtime** | CPU tests ~3 s; GPU verify ~seconds; sanitizer quick mode ~minutes |

g++ and nvcc are not on the planning machine: run on the GPU host or WSL.

## Sampling Rate

- **After every task:** CPU emulation tests (seconds, no GPU).
- **After every plan:** GPU `--verify` at the plan's checkpoint plus sanitizer quick run.
- **Before verify-work:** all verify PASS, sanitizer logs clean (pasted), both CSVs present.

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 3-01-01 | 01 | 1 | BM-01 | T-03-01 | exactly-once coverage, host asserts | CPU unit | `./test_batch_cpu` | W0 | pending |
| 3-01-02 | 01 | 1 | BM-01 | T-03-02 | unconditional barriers | build+grep | `make -f Makefile -f q2a.mk q2a SM=<sm>` ; grep `__syncthreads` | W0 | pending |
| 3-01-03 | 01 | 1 | BM-01 | T-03-01/02 | sanitizer clean | GPU checkpoint | `./q2a --verify`; `make -f Makefile -f q2a.mk q2a_sanitize SM=<sm>` | W0 | pending |
| 3-02-01 | 02 | 1 | BS-01 | T-03-04 | clipping, all d 1..1024 | CPU unit | `./test_batch_sort_cpu` | W0 | pending |
| 3-02-02 | 02 | 1 | BS-01 | T-03-05 | ping-pong, barriers | build+grep | `make -f Makefile -f q2b.mk q2b SM=<sm>` ; grep | W0 | pending |
| 3-02-03 | 02 | 1 | BS-01 | T-03-04/05 | sanitizer clean | GPU checkpoint | `./q2b --verify`; `make -f Makefile -f q2b.mk q2b_sanitize SM=<sm>` | W0 | pending |
| 3-03-01 | 03 | 2 | BM-02 | - | README index text | grep | `grep -q gbx README.md` | - | pending |
| 3-03-02 | 03 | 2 | BM-03, BS-02 | T-03-07 | sweep gated on PASS | GPU checkpoint | `./q2a --sweep`, `./q2b --sweep`, `wc -l results/q2*.csv` | W0 | pending |
| 3-03-03 | 03 | 2 | BM-03, BS-02 | T-03-07 | claims cite CSV | grep + review | README greps | - | pending |

## Wave 0 Requirements

- [ ] `tests/test_batch_cpu.cpp`, `common/batch_merge.cuh` (Plan 01 Task 1)
- [ ] `tests/test_batch_sort_cpu.cpp`, `common/batch_sort.cuh` (Plan 02 Task 1)
- [ ] drivers with `--verify` / `--verify --quick` / `--sweep` (Plan 01/02 Task 2)

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| GPU PASS + sanitizer logs | BM-01, BS-01 | no local GPU | Plan 01/02 checkpoint steps |
| Final-GPU sweeps | BM-03, BS-02 | no local GPU | Plan 03 checkpoint |
| Partner review of README paragraphs | BM-02, BM-03, BS-02 | judgment | Koshik reviews Q2a text, Alejandro reviews Q2b text |

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or a checkpoint
- [x] No 3 consecutive tasks without automated verify
- [x] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [ ] `wave_0_complete: true` after Plan 01/02 Task 1 pass

**Approval:** pending
