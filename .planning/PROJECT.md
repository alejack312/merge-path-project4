# Merge Big and Batch Sort Small (HPCA Project 4)

## What This Is

CUDA implementations of the GPU Merge Path algorithm (Green, McColl & Bader, ICS 2012) for the Sorbonne Université HPCA course (UM5IN952, L. Abbas Turki). The team is Koshik Seeburrun (P1) and Alejandro Jackson (P2). The deliverables are commented CUDA source code plus presentation slides: a single-block merge, a batched merge of many small pairs, a batched sort of many small arrays, and a multi-block partitioned merge of large arrays, each timed against the array size d.

## Core Value

Every kernel produces output identical to a CPU reference merge/sort, and its execution time vs d is measured and explained in the slides. A correct, well-commented, timed kernel beats a fast but unverified one.

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [ ] Q1 (8 pts): `mergeSmall_k` merges sorted A and B with |A|+|B| ≤ 1024 using one block (Algorithm 2: each thread binary-searches its diagonal)
- [ ] Q2a (4 pts): `mergeSmallBatch_k` merges N ≥ 1000 pairs (A_i, B_i) with |A_i|+|B_i| = d ≤ 1024 in one launch, using the given `Qt`/`tidx`/`gbx` indices; threadsPerBlock a multiple of d and ≤ 1024; any sufficiently large numBlocks; explain why the indices are needed; time vs d
- [ ] Q2b (4 pts): `sortSmallBatch_k` sorts many arrays M_i of size d ≤ 1024; time vs d
- [ ] Q3 (4 pts): multi-block merge of a large pair via a partitioning stage then a merging stage; time vs d
- [ ] CPU reference implementations (Algorithm 1 sequential merge, std::sort) and a randomized correctness harness for every kernel
- [ ] Timing harness (CUDA events, warm-up, repeated runs) writing CSV, plus plots for Q2a, Q2b, Q3
- [ ] Readable, well-commented code plus a README with build and run instructions
- [ ] Slides: 5–6 results slides (the subject says more than 4 and fewer than 7), plus code-explanation slides, for a talk of 8–10 minutes without questions

### Out of Scope

- Projects 1, 2, 3, 5 and 6 of the subject — the team was assigned Project 4 only (instructor confirmed by email on 23 Oct 2026)
- Thrust or CUB as the implementation of any graded kernel — the subject asks us to write the kernels; library sorts may appear only as timing baselines
- Non-integer key types and key-value pairs — not asked; add only if time remains
- Multi-GPU — not asked

## Context

- **Source documents:** `../Proj2026.pdf` (section 4, pp. 6–8) is the authoritative spec. The team planning doc is the Google Doc "HPCA - Merge Path Project SMART Specifications" (milestones, owners, 14 references: Green et al. 2012, Odeh et al. 2012, Siebert & Träff 2014, Satish et al. 2009, CUDA Programming Guide and Best Practices Guide, and others).
- **Course material:** `../sessionHPCA*/` labs, notably the batched reduction exercises TS12/TS13 (several small problems per block, the same idea as Q2a/Q2b) and `../Session1/TS3AddArrays1/timer.h`.
- **Subject reference [6]:** O. Green, R. McColl, D. A. Bader, "GPU Merge Path: A GPU Merging Algorithm", ICS 2012, doi:10.1145/2304576.2304621.
- **Status on 2026-11-28:** this repo is new and empty. The planning doc's internal milestones for Q1–Q3 (9, 16, 23 and 30 Nov) have passed. Any code Koshik has written elsewhere still needs to be merged in. Verify with him before Phase 1 to avoid duplicating work.
- **Hardware:** this Windows machine has no `nvcc` or `nvidia-smi`, so CUDA code must be compiled and run on a course or lab GPU machine or a hosted GPU notebook, like the course labs (`.ipynb`). Pick one GPU and use it for every timing run.

## Constraints

- **Timeline:** code and slides are due by email to L. Abbas Turki by **9 Dec 2026**; the presentation is **10 Dec 2026**. Leave buffer for rehearsal.
- **Presentation:** at most 16 min including questions (6–7 min results, 2–3 min code, 2–4 min Q&A); speaking time split evenly between the two partners, or all questions go to whoever spoke least.
- **Tech stack:** CUDA C/C++ compiled with `nvcc`; host-side C++ for the references and harness; Python/matplotlib only for plots.
- **Hardware:** a GPU is needed for every run; there is no local CUDA toolchain.
- **Grading:** based on code quality (readable, commented), the oral presentation, and the answers to questions.

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| One `.cu` per question plus a shared header (data generation, CPU reference, timing) | Each question is graded and presented separately; a shared harness avoids duplicated verification code | — Pending |
| Integer (`int`) keys | Matches the subject's examples; keeps the comparison logic simple | — Pending |
| Owners follow the planning doc: P1 Koshik (Q1, Q2b, Q3 partitioning), P2 Alejandro (Q2a, Q3 merging, measurement) | Speaking time stays even | — Pending |
| GSD config: standard granularity, quality model profile, research + plan check + verifier on | User choice at initialization (2026-11-28) | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd-transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd:complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-11-28 after initialization*
