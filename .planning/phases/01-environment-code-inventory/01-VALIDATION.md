---
phase: 1
slug: environment-code-inventory
status: draft
nyquist_compliant: true
wave_0_complete: false
created: 2026-12-01
---

# Phase 1 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | none (setup phase; command-output checks on the GPU host) |
| **Config file** | none |
| **Quick run command** | `grep -c PASS host-session.log` (laptop) / `make SM=XX probe && ./probe` (host) |
| **Full suite command** | `make SM=XX probe && ./probe` plus `g++ -O2 -std=c++17 -Icommon tests/test_merge_path_cpu.cpp -o t && ./t` (host) |
| **Estimated runtime** | ~30 seconds on the host |

---

## Sampling Rate

- **After every task:** run its grep or host command
- **After every plan wave:** run the full suite command on the host
- **Before `/gsd:verify-work`:** probe prints PASS, README Environment filled, INVENTORY.md has no TBD
- **Max feedback latency:** ~30 seconds (host), instant (grep)

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Threat Ref | Secure Behavior | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|------------|-----------------|-----------|-------------------|-------------|--------|
| 1-01-01 | 01 | 1 | ENV-01 | T-01-03 | N/A | grep | `grep -c "print_device_info" src/probe.cu` | ❌ W0 | ⬜ pending |
| 1-01-02 | 01 | 1 | ENV-03 | T-01-02 | LF-only Makefile | grep | `grep -F -c -- "-O3 -std=c++17 -lineinfo -arch=sm_\$(SM)" Makefile` | ❌ W0 | ⬜ pending |
| 1-02-01 | 02 | 2 | ENV-01 | T-02-01 | no secrets in logs | manual (host) | `make SM=XX probe && ./probe` prints GPU line and PASS | ❌ W0 | ⬜ pending |
| 1-02-02 | 02 | 2 | ENV-03 | — | N/A | manual (host) | `make -n SM=XX probe \| grep -- "-O3 -std=c++17 -lineinfo -arch=sm_"` | ❌ W0 | ⬜ pending |
| 1-02-03 | 02 | 2 | ENV-02 | — | N/A | grep | `grep -c TBD INVENTORY.md` returns 0 | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `src/probe.cu` — ENV-01 smoke + CUB/Thrust header proof (Plan 01)
- [ ] `Makefile` — ENV-03 (Plan 01)
- [ ] `INVENTORY.md` template — ENV-02 (Plan 01)

No framework install needed. Existing `tests/test_merge_path_cpu.cpp` is a bonus check on the host.

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Probe compiles and runs on GPU | ENV-01 | No nvcc/GPU on laptop | Run Plan 02 Task 2 on the host, paste output to host-session.log |
| nvcc version and GPU recorded in README | ENV-01 | Values come from host | Compare README lines to host-session.log |
| Notebook flags equal Makefile flags | ENV-03 | Notebook lives on host | Diff the two flag strings by eye/grep |
| Koshik's code inventoried | ENV-02 | Needs a human | Plan 02 Task 3 |

---

## Validation Sign-Off

- [x] All tasks have `<automated>` verify or Wave 0 dependencies
- [x] Sampling continuity: grep checks on laptop, host command for compile steps
- [ ] Wave 0 covers all MISSING references (after Plan 01)
- [x] No watch-mode flags
- [x] Feedback latency acceptable
- [x] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
