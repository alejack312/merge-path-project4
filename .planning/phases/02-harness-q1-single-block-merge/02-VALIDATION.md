---
phase: 2
slug: harness-q1-single-block-merge
status: draft
nyquist_compliant: true
wave_0_complete: false
created: 2026-12-01
---

# Phase 2 — Validation Strategy

> Per-phase validation contract. No local g++ or nvcc: grep gates run locally, compile/run gates run on a g++ host or the GPU host (checkpoints).

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | none: plain C++ `main`, PASS/FAIL lines, nonzero exit on failure |
| **Config file** | `Makefile` (targets `test_cpu`, `q1`, `sanitize`) |
| **Quick run command** | `make test_cpu && ./test_cpu` (needs g++; WSL `apt install g++` or docker gcc) |
| **GPU run command** | `make q1 SM=<sm> && ./q1 --all` |
| **Full suite command** | `./q1 --all && ./q1 --time && make sanitize SM=<sm>` |
| **Estimated runtime** | CPU suite and `q1 --all` seconds; sanitize minutes (uses --quick) |

---

## Sampling Rate

- **After every task:** grep gates from the task's `<automated>` command (local), plus `./test_cpu` when g++ is available
- **After every plan wave:** the wave's checkpoint (CPU suite, `./q1 --all`, `./q1 --time`, `make sanitize`)
- **Before `/gsd:verify-work`:** all four checkpoints approved
- **Max feedback latency:** local grep gates immediate; compile/run gates bounded by human checkpoint

---

## Per-Task Verification Map

> The local grep gates are only static sanity checks. The human checkpoints (CPU suite, `./q1 --all`, `./q1 --time`, `make sanitize SM=<sm>`) are the real correctness gates.

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 2-01-01 | 01 | 1 | HARN-02, HARN-03 | T-02-01 | N/A | static + syntax | `grep -c "firstBad" common/check.h`; `grep -c "struct Tagged" common/edge_cases.h` | ❌ W0 | ⬜ pending |
| 2-01-02 | 01 | 1 | HARN-01, MP-01 | T-02-01 | N/A | static (one-search gate) | `grep -rn "while (lo < hi)" common src tests \| wc -l` equals 1 | ✅ | ⬜ pending |
| 2-01-03 | 01 | 1 | HARN-02, HARN-03 | T-02-02 | N/A | host run (checkpoint) | `make test_cpu && ./test_cpu` ends ALL PASS, 1024 `PASS n=` lines | ❌ W0 | ⬜ pending |
| 2-02-01 | 02 | 2 | MP-02, MP-01 | T-02-03 | n=0 skips launch; n<=1024 asserted | static | `grep -c "merge_path_element" src/q1_merge_small.cu`; one-search gate | ❌ W0 | ⬜ pending |
| 2-02-02 | 02 | 2 | MP-02, HARN-03 | T-02-03 | bounds via memcheck | GPU run (checkpoint) | `./q1 --all` ends ALL PASS, 1024 `PASS n=` lines | ❌ W0 | ⬜ pending |
| 2-03-01 | 03 | 3 | HARN-04 | T-02-05 | N/A | static | `grep -c "time_kernel_stats" common/cuda_utils.h` | ❌ W0 | ⬜ pending |
| 2-03-03 | 03 | 3 | HARN-04 | T-02-06 | rows carry GPU/seed | GPU smoke (checkpoint) | `./q1 --time && tail -3 results/q1.csv` has GPU name, reps >= 10, correct=1 | ❌ W0 | ⬜ pending |
| 2-04-01 | 04 | 3 | HARN-05 | T-02-07 | quoted "$@" | static | `bash -n scripts/sanitize.sh` | ❌ W0 | ⬜ pending |
| 2-04-02 | 04 | 3 | HARN-05 | T-02-07 | 0 errors | GPU (checkpoint) | `make sanitize SM=<sm>` exit 0 | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] A host C++ compiler (g++ in WSL or docker) to run `test_cpu`; blocks even the CPU suite
- [ ] `common/edge_cases.h` shared by CPU test and GPU driver (plan 01)
- [ ] Negative control proving `check_equal` reports the first bad index (plan 01)
- [ ] `common/csv_log.h`, `gpu_info()`, `scripts/sanitize.sh`, Makefile targets (plans 03, 04)
- [ ] Phase 1 Makefile (SM/FLAGS/NVCC variables); plan 01 creates a compatible one only if absent

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Q1 passes every size 1..1024 on a real GPU | MP-02 | no local GPU | plan 02 Task 2: `./q1 --all` |
| CSV row has real GPU name, median of >= 10 reps | HARN-04 | no local GPU | plan 03 Task 3 |
| memcheck/racecheck/synccheck clean | HARN-05 | compute-sanitizer only on GPU host | plan 04 Task 2: `make sanitize` |
| Alejandro review of Q1 kernel | MP-02 | human judgment | plan 02 Task 2 step 4 |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or a checkpoint
- [x] Sampling continuity: grep gates on every auto task, checkpoints per plan
- [ ] Wave 0 covers all MISSING references
- [x] No watch-mode flags
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
